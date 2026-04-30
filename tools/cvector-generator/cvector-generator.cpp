#include "ggml.h"
#include "gguf.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "pca.hpp"
#include "mean.hpp"

#include <clocale>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>


//////////////////////////////////////////////////
// utils

template <class Iter>
static std::string tokens_to_str(llama_context * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += common_token_to_piece(ctx, *begin);
    }

    return ret;
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    CPU only:   %s -m ./llama-3.Q4_K_M.gguf\n", argv[0]);
    printf("\n    with GPU:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99\n", argv[0]);
    printf("\n    advanced:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100\n", argv[0]);
    printf("\n    using mean: %s -m ./llama-3.Q4_K_M.gguf --method mean\n", argv[0]);
    printf("\n");
}

static size_t common_prefix_len(
    const std::vector<llama_token> & a,
    const std::vector<llama_token> & b
) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

static size_t span_begin_from_common_prefix(size_t common_prefix, size_t n_tokens) {
    GGML_ASSERT(n_tokens > 0);

    // If one side is a strict prefix of the other, there is no divergent suffix
    // on that shorter side. Use the final real token instead of inventing pad
    // tokens or returning an empty span.
    if (common_prefix >= n_tokens) {
        return n_tokens - 1;
    }

    return common_prefix;
}

//////////////////////////////////////////////////


// cb_eval is reused for each pair of positive - negative prompt.
//
// Design note:
// Control-vector training should not require positive and negative examples to
// have the same token length. We capture each sequence at its native length,
// pool a real-token span into one vector per layer, then subtract those pooled
// vectors. This avoids padding tokens becoming part of the learned direction.
struct callback_data {
    ggml_context * ctx_ggml = nullptr;   // holds v_pos, v_neg, v_diff

    int n_layers = 0;
    int n_tokens = 0;
    bool is_eval_pos = true;

    // Span begins are inclusive. The span end is the real sequence length.
    // In practice these are usually the first divergent token after a shared
    // prefix, but they may be zero for unpaired/freeform prompt files.
    size_t pos_span_begin = 0;
    size_t neg_span_begin = 0;

    // each element of the vector correspond to one layer
    std::vector<struct ggml_tensor *> v_pos;  // matrices [n_embd, n_pos_tokens]
    std::vector<struct ggml_tensor *> v_neg;  // matrices [n_embd, n_neg_tokens]
    std::vector<struct ggml_tensor *> v_diff; // matrices [n_embd, 1]

    // save a tensor into either v_pos or v_neg (decided by is_eval_pos)
    void save_tensor_for_layer(struct ggml_tensor * t) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);

        if (ctx_ggml == nullptr) {
            // alloc a new ctx_ggml if needed
            struct ggml_init_params params_ggml = {
                /*.mem_size   =*/ ggml_tensor_overhead() * n_layers * 3u,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ctx_ggml = ggml_init(params_ggml);
        }

        // copy tensor data
        const size_t n_bytes = ggml_nbytes(t);
        struct ggml_tensor * t_layer = ggml_new_tensor_2d(ctx_ggml, t->type, t->ne[0], t->ne[1]);
        t_layer->data = malloc(n_bytes); // TODO @ngxson : get rid of this malloc somehow
        if (t_layer->data == nullptr) {
            throw std::bad_alloc();
        }
        ggml_backend_tensor_get(t, t_layer->data, 0, n_bytes);
        ggml_set_name(t_layer, ggml_get_name(t));
        //print_debug_tensor(t_layer);

        if (is_eval_pos) {
            v_pos.push_back(t_layer);
        } else {
            v_neg.push_back(t_layer);
        }
    }

    struct ggml_tensor * calc_layer_pooled_diff(
        struct ggml_tensor * pos,
        struct ggml_tensor * neg,
        size_t pos_begin,
        size_t neg_begin
    ) {
        GGML_ASSERT(pos->type == GGML_TYPE_F32);
        GGML_ASSERT(neg->type == GGML_TYPE_F32);
        GGML_ASSERT(pos->ne[0] == neg->ne[0]);
        GGML_ASSERT(pos->ne[1] > 0);
        GGML_ASSERT(neg->ne[1] > 0);
        GGML_ASSERT(pos_begin < (size_t) pos->ne[1]);
        GGML_ASSERT(neg_begin < (size_t) neg->ne[1]);

        const int n_embd = pos->ne[0];
        const int n_pos  = pos->ne[1];
        const int n_neg  = neg->ne[1];

        const float pos_scale = 1.0f / float(n_pos - int(pos_begin));
        const float neg_scale = 1.0f / float(n_neg - int(neg_begin));

        struct ggml_tensor * diff = ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, 1);
        ggml_format_name(diff, "pooled_diff_%s", pos->name);
        diff->data = malloc(ggml_nbytes(diff));
        if (diff->data == nullptr) {
            throw std::bad_alloc();
        }

        for (int col = 0; col < n_embd; ++col) {
            float pos_sum = 0.0f;
            float neg_sum = 0.0f;

            for (int row = int(pos_begin); row < n_pos; ++row) {
                pos_sum += ggml_get_f32_nd(pos, col, row, 0, 0);
            }
            for (int row = int(neg_begin); row < n_neg; ++row) {
                neg_sum += ggml_get_f32_nd(neg, col, row, 0, 0);
            }

            ggml_set_f32_nd(diff, col, 0, 0, 0, pos_sum * pos_scale - neg_sum * neg_scale);
        }

        return diff;
    }

    // Calculate one pooled diff vector per layer.
    //
    // Old behavior subtracted full [n_embd, n_tokens] tensors elementwise, which
    // forced equal token lengths and encouraged unsafe padding. New behavior:
    //   1. evaluate pos and neg at their native lengths;
    //   2. pool a real-token span for each side;
    //   3. subtract pooled vectors;
    //   4. append one row per prompt pair per layer to the training matrix.
    //
    // NOTE: final layer is ignored. we only have (n_layers - 1) to process.
    std::vector<struct ggml_tensor *> calc_diff() {
        GGML_ASSERT(v_pos.size() == v_neg.size());
        GGML_ASSERT((int) v_pos.size() == n_layers - 1);

        for (size_t il = 0; il < v_pos.size(); ++il) {
            auto diff = calc_layer_pooled_diff(v_pos[il], v_neg[il], pos_span_begin, neg_span_begin);
            v_diff.push_back(diff);
        }

        return v_diff; // for convenience, return the result std::vector
    }

    // we don't implement destructor, because we want to reuse callback_data. we just want to free the tensors
    void reset() {
        for (auto ptr : v_pos) free(ptr->data);
        for (auto ptr : v_neg) free(ptr->data);
        for (auto ptr : v_diff) free(ptr->data);
        v_pos.clear();
        v_neg.clear();
        v_diff.clear();
        if (ctx_ggml) {
            ggml_free(ctx_ggml);
        }
        ctx_ggml = nullptr;
        n_tokens = 0;
        is_eval_pos = true;
        pos_span_begin = 0;
        neg_span_begin = 0;
    }
};

/**
 * process_ctx is used to store the ggml context for pre-post processing the diff vectors
 * in short, input => v_diff and output => v_final
 */
struct train_context {
    ggml_context * ctx_ggml;
    int n_embd;
    int n_layers;

    /* pair of prompts to be used for generating final vector */
    std::vector<std::string> positive_entries;
    std::vector<std::string> negative_entries;

    // each element of the vector correspond to one layer
    // NOTE: the last layer is discard. therefore, we will have (n_layers - 1) elements here
    // NOTE (2): v_diff is transposed from v_diff_tmp
    std::vector<struct ggml_tensor *> v_diff;  // vector of matrices of size [m, n_embd] where m ~= n_pairs
    std::vector<struct ggml_tensor *> v_final; // vector of vectors of size [n_embd] to be written to file

    // to easily re-alloc when concat v_diff, we temporary store v_diff in a vector instead of a tensor
    // v_diff_tmp will get converted unto v_diff later on
    std::vector<std::vector<uint8_t>> v_diff_tmp;

    train_context(int n_embd_, int n_layers_) {
        n_embd = n_embd_;
        n_layers = n_layers_;
        struct ggml_init_params params_ggml = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_layers - 1) * 2u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_ggml = ggml_init(params_ggml);
        for (int il = 0; il < n_layers - 1; il++) {
            std::vector<uint8_t> empty;
            v_diff_tmp.push_back(empty);
            auto t = ggml_new_tensor_1d(ctx_ggml, GGML_TYPE_F32, n_embd);
            t->data = malloc(ggml_nbytes(t)); // TODO: get rid of malloc if possible
            if (t->data == nullptr) {
                throw std::bad_alloc();
            }
            v_final.push_back(t);
        }
    }

    // add new rows into existing tensor in v_diff_tmp
    void concat_diff_tmp(const std::vector<struct ggml_tensor *> & diff_filtered) {
        GGML_ASSERT((int) diff_filtered.size() == n_layers - 1);
        for (int il = 0; il < n_layers - 1; il++) {
            auto t = diff_filtered[il];
            GGML_ASSERT(t->ne[0] == n_embd);
            GGML_ASSERT(t->ne[1] == 1);

            auto & diff_tmp = v_diff_tmp[il];
            const size_t curr_size = diff_tmp.size();
            diff_tmp.resize(curr_size + ggml_nbytes(t));
            memcpy(diff_tmp.data() + curr_size, t->data, ggml_nbytes(t));
        }
    }

    // build the v_diff tensors from v_diff_tmp (v_diff need to be transposed)
    // TODO @ngxson : maybe add option NOT to transpose v_diff; will be useful for "mean" method
    void build_v_diff(bool transpose) {
        printf("build_v_diff\n");
        for (int il = 0; il < n_layers - 1; il++) {
            auto & diff_tmp = v_diff_tmp[il];
            const int n_elem = diff_tmp.size() / sizeof(float);
            GGML_ASSERT(n_elem % n_embd == 0);
            const int n_rows = n_elem / n_embd;
            GGML_ASSERT(n_rows > 0);

            struct ggml_tensor * diff = transpose
                ? ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_rows, n_embd)
                : ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, n_rows);
            ggml_set_name(diff, (std::string("diff_") + std::to_string(il)).c_str());
            diff->data = malloc(ggml_nbytes(diff)); // TODO: get rid of this malloc if possible
            if (diff->data == nullptr) {
                throw std::bad_alloc();
            }

            if (transpose) {
                // copy data & transpose
                float * arr = (float *) diff_tmp.data();
                for (int ir = 0; ir < n_rows; ++ir) {
                    for (int ic = 0; ic < n_embd; ++ic) {
                        float f = arr[ir*n_embd + ic];
                        ggml_set_f32_nd(diff, ir, ic, 0, 0, f);
                    }
                }
            } else {
                // only copy
                memcpy(diff->data, diff_tmp.data(), ggml_nbytes(diff));
            }
            v_diff.push_back(diff);
            print_debug_tensor(diff);
            // free memory of diff_tmp
            diff_tmp.resize(0);
        }
    }

    ~train_context() {
        for (auto ptr : v_final) free(ptr->data);
        for (auto ptr : v_diff) free(ptr->data);
        // no need to free v_diff_tmp, since we didn't use malloc
        ggml_free(ctx_ggml);
    }
};

struct tokenized_prompt {
    std::vector<llama_token> tokens_pos;
    std::vector<llama_token> tokens_neg;
    size_t pos_span_begin = 0;
    size_t neg_span_begin = 0;

    tokenized_prompt(llama_context * ctx, const std::string & pos, const std::string & neg) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);

        tokens_pos = common_tokenize(ctx, pos, add_bos, true);
        tokens_neg = common_tokenize(ctx, neg, add_bos, true);

        if (tokens_pos.empty() || tokens_neg.empty()) {
            throw std::runtime_error("tokenized positive and negative entries must both be non-empty");
        }

        // Prefer semantic/span alignment over length alignment.
        // If the pair shares a prompt prefix, compare only the divergent suffixes.
        // If the strings are entirely different, common_prefix is zero and we pool
        // each full sequence. If one side is a prefix of the other, use the final
        // token on the shorter side rather than synthesizing a padding span.
        const size_t common_prefix = common_prefix_len(tokens_pos, tokens_neg);
        pos_span_begin = span_begin_from_common_prefix(common_prefix, tokens_pos.size());
        neg_span_begin = span_begin_from_common_prefix(common_prefix, tokens_neg.size());
    }
};

//////////////////////////////////////////////////

template <typename T>
static std::string to_string(const T & val) {
    std::stringstream ss;
    ss << val;
    return ss.str();
}

static std::vector<std::string> ctrlvec_load_prompt_file(std::string path, bool skip_empty_lines) {
    std::vector<std::string> output;
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "error: unable to open file: %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    while (std::getline(file, line)) {
        bool is_skip = skip_empty_lines && line.empty();
        if (!is_skip) {
            string_process_escapes(line);
            output.push_back(line);
        }
    }
    file.close();
    return output;
}

//////////////////////////////////////////////////

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = (callback_data *) user_data;
    static const char * l_out_name = "l_out";
    const bool is_l_out = strncmp(t->name, l_out_name, strlen(l_out_name)) == 0;

    if (ask) {
        return is_l_out;
    }

    // n_tokens must be the exact native sequence length for this eval. Do not
    // compare against pair max length; positive and negative may differ.
    if (!is_l_out || t->ne[1] != cb_data->n_tokens) {
        return true;
    }

    // save the tensor to current context
    cb_data->save_tensor_for_layer(t);
    return true;
}

static bool get_hidden_layers(llama_context * ctx, const std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(tokens.data()), tokens.size()))) {
        fprintf(stderr, "%s : failed to eval\n", __func__);
        return false;
    }
    return true;
}

static void export_gguf(const std::vector<struct ggml_tensor *> & v_ctrl, const std::string fname, const std::string model_hint) {
    struct gguf_context * ctx = gguf_init_empty();

    const std::string arch = "controlvector";
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    gguf_set_val_str(ctx, (arch + ".model_hint").c_str(), model_hint.c_str());
    gguf_set_val_i32(ctx, (arch + ".layer_count").c_str(), v_ctrl.size());

    for (size_t i = 0; i < v_ctrl.size(); ++i) {
        gguf_add_tensor(ctx, v_ctrl[i]);
        print_debug_tensor(v_ctrl[i]);
        printf("Added tensor: %s\n", v_ctrl[i]->name);
    }

    printf("%s: writing file...\n", __func__);
    gguf_write_to_file(ctx, fname.c_str(), false);
    printf("%s: wrote file '%s'\n", __func__, fname.c_str());
    gguf_free(ctx);
}

/**
 * Load prompt files and completion file.
 * Then format each pair of prompt + completion to make an entry.
 */
static int prepare_entries(common_params & params, train_context & ctx_train) {
    // load prompts
    std::vector<std::string> positive_prompts = ctrlvec_load_prompt_file(params.cvector_positive_file, true);
    std::vector<std::string> negative_prompts = ctrlvec_load_prompt_file(params.cvector_negative_file, true);
    if (positive_prompts.size() != negative_prompts.size()) {
        fprintf(stderr, "number of positive and negative prompts must be equal\n");
        return 1;
    }
    if (positive_prompts.empty()) {
        fprintf(stderr, "must provide at least one prompt pair\n");
        return 1;
    }
    ctx_train.positive_entries = positive_prompts;
    ctx_train.negative_entries = negative_prompts;
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    params.out_file = "control_vector.gguf";

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CVECTOR_GENERATOR, print_usage)) {
        return 1;
    }

    if (params.n_pca_iterations % params.n_pca_batch != 0) {
        fprintf(stderr, "PCA iterations must by multiply of PCA batch size\n");
        return 1;
    }


    callback_data cb_data;

    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    llama_print_build_info();
    llama_backend_init();
    llama_numa_init(params.numa);

    // load the model to get hparams
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    // int n_ctx = llama_n_ctx(ctx);
    int n_layers = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);

    // get model hint param (a.k.a model arch name)
    char model_hint[128];
    llama_model_meta_val_str(model, "general.architecture", model_hint, 128);

    // init train_context
    train_context ctx_train(n_embd, n_layers);

    // load and prepare entries for training
    if (prepare_entries(params, ctx_train) != 0) {
        llama_backend_free();
        return 1;
    }

    // Pretokenize everything so native lengths and comparison spans are known.
    // We count actual tokens, not max-padded lengths, because this implementation
    // intentionally does not pad control-vector examples.
    std::vector<tokenized_prompt> tokenized_prompts;
    size_t n_total_tokens = 0;
    for (size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        tokenized_prompt t(ctx, ctx_train.positive_entries[i], ctx_train.negative_entries[i]);
        n_total_tokens += t.tokens_pos.size() + t.tokens_neg.size();
        tokenized_prompts.push_back(std::move(t));
    }

    std::cout << "n_total_tokens: " << n_total_tokens << std::endl;

    for (size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        bool success = false;
        const tokenized_prompt & t = tokenized_prompts[i];

        cb_data.n_layers = n_layers;
        cb_data.pos_span_begin = t.pos_span_begin;
        cb_data.neg_span_begin = t.neg_span_begin;

        printf("Evaluating prompt[%d/%d]: \"%s\" - \"%s\" (pos=%d tokens, neg=%d tokens, pos_span_begin=%d, neg_span_begin=%d)\n",
            (int) i + 1, (int) ctx_train.positive_entries.size(),
            tokens_to_str(ctx, t.tokens_pos.cbegin(), t.tokens_pos.cend()).c_str(),
            tokens_to_str(ctx, t.tokens_neg.cbegin(), t.tokens_neg.cend()).c_str(),
            (int) t.tokens_pos.size(),
            (int) t.tokens_neg.size(),
            (int) t.pos_span_begin,
            (int) t.neg_span_begin);

        cb_data.is_eval_pos = true;
        cb_data.n_tokens = (int) t.tokens_pos.size();
        success = get_hidden_layers(ctx, t.tokens_pos);
        if (!success) break;

        cb_data.is_eval_pos = false;
        cb_data.n_tokens = (int) t.tokens_neg.size();
        success = get_hidden_layers(ctx, t.tokens_neg);
        if (!success) break;

        // Calculate one pooled positive-minus-negative vector per layer.
        // No padding tokens are created or accumulated.
        auto v_diff = cb_data.calc_diff();

        // save & concat the diff to ctx_train
        ctx_train.concat_diff_tmp(v_diff);

        // reset for next iteration
        cb_data.reset();
    }

    // done with the model, we can now free it to make gain some memory
    printf("Done evaluate prompts, unload model...\n");

    bool use_pca = params.cvector_dimre_method == DIMRE_METHOD_PCA;

    // prepare ctx_train for PCA
    ctx_train.build_v_diff(use_pca);

    if (use_pca) {
        // run PCA
        PCA::pca_params pca_params;
        pca_params.n_threads    = params.cpuparams.n_threads;
        pca_params.n_batch      = params.n_pca_batch;
        pca_params.n_iterations = params.n_pca_iterations;
        PCA::run_pca(pca_params, ctx_train.v_diff, ctx_train.v_final);
    } else {
        // run mean
        mean::run(ctx_train.v_diff, ctx_train.v_final);
    }

    // write output vectors to gguf
    export_gguf(ctx_train.v_final, params.out_file, model_hint);

    llama_backend_free();

    return 0;
}
