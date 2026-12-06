/*
 * kimodo_capi.h -- stable C ABI for kimodo.cpp.
 *
 * All entry points are implemented as an exception firewall.  Neural graph
 * execution is enabled only after its converted tensors pass reference tests.
 */
#pragma once

#include <stdint.h>

#if defined(KIMODO_SHARED)
#  if defined(_WIN32) && !defined(__MINGW32__)
#    if defined(KIMODO_BUILD)
#      define KIMODO_API __declspec(dllexport)
#    else
#      define KIMODO_API __declspec(dllimport)
#    endif
#  else
#    define KIMODO_API __attribute__((visibility("default")))
#  endif
#else
#  define KIMODO_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define KIMODO_CAPI_ABI_VERSION 1

typedef struct kimodo_model kimodo_model;
typedef struct kimodo_motion kimodo_motion;

typedef enum kimodo_device {
    KIMODO_DEVICE_AUTO = 0,
    KIMODO_DEVICE_CPU = 1,
    KIMODO_DEVICE_VULKAN = 2,
} kimodo_device;

typedef struct kimodo_runtime_options {
    uint32_t size;              /* caller sets sizeof(kimodo_runtime_options) */
    uint32_t threads;           /* 0 selects the runtime default */
    kimodo_device device;
    const char *backend_dir;    /* NULL selects the executable/library directory */
} kimodo_runtime_options;

typedef struct kimodo_generation_options {
    uint32_t size;              /* caller sets sizeof(kimodo_generation_options) */
    uint64_t seed;
    uint32_t frames;
    uint32_t diffusion_steps;
    float text_cfg_weight;
    float constraint_cfg_weight;
} kimodo_generation_options;

/* A borrowed, row-major [1, 1, 4096] F32 LLM2Vec embedding. */
typedef struct kimodo_embedding {
    const float *data;
    uint32_t values;            /* must be exactly 4096 */
} kimodo_embedding;

/* Returns KIMODO_CAPI_ABI_VERSION. */
KIMODO_API int kimodo_abi_version(void);

/*
 * Load a converted motion model. `text_gguf` is optional only for a
 * precomputed-embedding workflow; ordinary prompt generation requires it.
 * `text_adapter_gguf` is the merged or separately converted LLM2Vec adapter.
 * On failure returns NULL and writes a NUL-terminated reason if `err` permits.
 */
KIMODO_API kimodo_model *kimodo_model_load(
    const char *motion_gguf,
    const char *text_gguf,
    const char *text_adapter_gguf,
    const kimodo_runtime_options *options,
    char *err,
    int err_len);

KIMODO_API void kimodo_model_free(kimodo_model *model);
KIMODO_API const char *kimodo_model_last_error(const kimodo_model *model);

/* Prompt is UTF-8. Returns an owning motion or NULL on failure. */
KIMODO_API kimodo_motion *kimodo_generate(
    kimodo_model *model,
    const char *prompt,
    const kimodo_generation_options *options,
    char *err,
    int err_len);

/*
 * Denoiser-only entry point.  This is the first supported integration
 * boundary and deliberately does not start Python or load a text runtime.
 */
KIMODO_API kimodo_motion *kimodo_generate_embedding(
    kimodo_model *model,
    const kimodo_embedding *embedding,
    const kimodo_generation_options *options,
    char *err,
    int err_len);

KIMODO_API void kimodo_motion_free(kimodo_motion *motion);
KIMODO_API int kimodo_motion_frames(const kimodo_motion *motion);
KIMODO_API int kimodo_motion_joints(const kimodo_motion *motion);
/* Borrowed row-major buffers, valid until kimodo_motion_free: [T,J,4], [T,3]. */
KIMODO_API const float *kimodo_motion_local_rotations_xyzw(const kimodo_motion *motion);
KIMODO_API const float *kimodo_motion_root_positions(const kimodo_motion *motion);

/* ------------------------------------------------------------------------
 * kimodo.cpp-plus T8 additions.  Purely additive: the ABI version above and
 * every existing struct/function keep their v1 layout and semantics.
 * ------------------------------------------------------------------------ */

/* Upstream kimodo/model/cfg.py CFG_TYPES. */
typedef enum kimodo_cfg_type {
    KIMODO_CFG_NOCFG = 0,
    KIMODO_CFG_REGULAR = 1,
    KIMODO_CFG_SEPARATED = 2,
} kimodo_cfg_type;

/* Parameters for the raw-feature generation entry points.  All pointers stay
 * owned by the caller and are only read during the call. */
typedef struct kimodo_feature_options {
    uint32_t size;              /* caller sets sizeof(kimodo_feature_options) */
    uint64_t seed;
    uint32_t frames;            /* per-sample length unless num_frames is set */
    uint32_t diffusion_steps;
    uint32_t num_samples;       /* ignored when num_frames is set */
    kimodo_cfg_type cfg_type;
    float text_cfg_weight;
    float constraint_cfg_weight;
    float first_heading_angle;
    uint32_t has_first_heading_angle; /* nonzero: use first_heading_angle */
    const uint32_t *num_frames;       /* optional [num_frames_count] */
    uint32_t num_frames_count;
    const char *constraints_json;     /* optional NUL-terminated JSON document */
    const float *initial_noise;       /* optional [num_samples, max_frames, motion_dim] */
    uint32_t initial_noise_values;
    /* Externally built normalized condition (spec sections 7 and 9.4).
     * observed and observed_mask must be supplied together; condition_values is
     * num_samples * max_frames * motion_dim.  first_heading is an independent
     * optional [num_samples] per-sample initial heading; it is honoured with or
     * without observed/mask and is merged into the constraint-built condition
     * on the constraints_json path. */
    const float *observed;
    const float *observed_mask;
    uint32_t condition_values;
    const float *first_heading;
    uint32_t first_heading_count;
} kimodo_feature_options;

/* Owning batch of UNNORMALIZED motion-representation features [B,T,D]. */
typedef struct kimodo_motion_features kimodo_motion_features;

/* Embedding- and text-conditioned batched generation (CFG type/weights,
 * first-heading angle, per-sample frames, constraints JSON, deterministic
 * noise and externally built conditions are all read from options).
 *
 * kimodo_generate_features lends exactly ONE embedding; it is shared by every
 * sample of the resolved batch (batch = num_frames_count when options->num_frames
 * is set, otherwise max(1, options->num_samples)).  Per-sample embeddings are
 * not part of ABI v1. */
KIMODO_API kimodo_motion_features *kimodo_generate_features(
    kimodo_model *model,
    const kimodo_embedding *embedding,
    const kimodo_feature_options *options,
    char *err,
    int err_len);
KIMODO_API kimodo_motion_features *kimodo_generate_text_features(
    kimodo_model *model,
    const char *prompt,
    const kimodo_feature_options *options,
    char *err,
    int err_len);
/* Constraint-conditioned generation: requires options->constraints_json
 * (non-empty).  options->size is validated first, so a wrong-size struct always
 * reports "invalid kimodo_feature_options" instead of a constraints_json error.
 * Otherwise equivalent to kimodo_generate_features. */
KIMODO_API kimodo_motion_features *kimodo_generate_constraints(
    kimodo_model *model,
    const kimodo_embedding *embedding,
    const kimodo_feature_options *options,
    char *err,
    int err_len);

KIMODO_API void kimodo_motion_features_free(kimodo_motion_features *features);
KIMODO_API int kimodo_motion_features_num_samples(const kimodo_motion_features *features);
/* Valid frame count of the FIRST sample (0 for a null handle).  Equivalent to
 * kimodo_motion_features_sample_frames(features, 0) for a non-empty batch;
 * use max_frames() for the padded batch extent and sample_frames(i) for the
 * per-sample counts. */
KIMODO_API int kimodo_motion_features_frames(const kimodo_motion_features *features);
/* Padded batch extent max(frames[i]); the data buffer is
 * [num_samples, max_frames, motion_dim]. */
KIMODO_API int kimodo_motion_features_max_frames(const kimodo_motion_features *features);
KIMODO_API int kimodo_motion_features_motion_dim(const kimodo_motion_features *features);
/* Per-sample valid frame count; -1 on invalid input. */
KIMODO_API int kimodo_motion_features_sample_frames(const kimodo_motion_features *features,
                                                    int sample);
/* Borrowed row-major [num_samples, max_frames, motion_dim] buffer. */
KIMODO_API const float *kimodo_motion_features_data(const kimodo_motion_features *features);
/* Renormalize + decode one sample into the legacy local-quaternion/root output. */
KIMODO_API kimodo_motion *kimodo_motion_from_features(
    kimodo_model *model,
    const kimodo_motion_features *features,
    uint32_t sample,
    char *err,
    int err_len);

/* Model metadata validated at load time. */
KIMODO_API int kimodo_model_motion_dim(const kimodo_model *model);
KIMODO_API int kimodo_model_joints(const kimodo_model *model);
KIMODO_API const char *kimodo_model_skeleton(const kimodo_model *model);

KIMODO_API const char *kimodo_cfg_type_name(kimodo_cfg_type type);
/* Returns a kimodo_cfg_type or -1 for an unknown name. */
KIMODO_API int kimodo_cfg_type_parse(const char *name);

#ifdef __cplusplus
}
#endif
