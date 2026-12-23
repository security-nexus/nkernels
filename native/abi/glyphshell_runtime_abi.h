#ifndef GLYPHSHELL_RUNTIME_ABI_H
#define GLYPHSHELL_RUNTIME_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum glyphshell_runtime_error_category {
    GLYPHSHELL_RUNTIME_ERROR_NONE = 0,
    GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT = 1,
    GLYPHSHELL_RUNTIME_ERROR_INCOMPATIBLE_IDENTITY = 2,
    GLYPHSHELL_RUNTIME_ERROR_NOT_SUPPORTED = 3,
    GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE = 4,
    GLYPHSHELL_RUNTIME_ERROR_OUT_OF_MEMORY = 5,
    GLYPHSHELL_RUNTIME_ERROR_CANCELLED = 6,
    GLYPHSHELL_RUNTIME_ERROR_TIMEOUT = 7,
    GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE = 8,
    GLYPHSHELL_RUNTIME_ERROR_CORRUPT_STATE = 9,
    GLYPHSHELL_RUNTIME_ERROR_BUSY = 10,
    GLYPHSHELL_RUNTIME_ERROR_INTERNAL = 11
} glyphshell_runtime_error_category;

typedef struct glyphshell_runtime_result {
    int32_t status_code;
    int32_t error_category;
    const uint8_t* detail_utf8;
    uint64_t native_diagnostic_id;
    uint8_t recoverable;
    uint8_t fallback_used;
    uint16_t reserved16;
    uint32_t reserved32;
} glyphshell_runtime_result;

/* Releases detail_utf8 and clears the result. Safe on zero-initialized results. */
void glyphshell_runtime_result_release(glyphshell_runtime_result* result);

#define GLYPHSHELL_TENSORRT_ABI_VERSION 4
#define GLYPHSHELL_TENSORRT_MAX_RANK 8
#define GLYPHSHELL_TENSORRT_MAX_TENSOR_NAME_BYTES 256

typedef struct glyphshell_tensorrt_probe_report {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t tensor_rt_compile_version;
    int32_t tensor_rt_runtime_version;
    int32_t cuda_driver_version;
    int32_t cuda_runtime_version;
    int32_t device_id;
    int32_t compute_major;
    int32_t compute_minor;
    uint64_t total_device_memory_bytes;
    uint8_t runtime_created;
    uint8_t builder_created;
    uint8_t fast_fp16;
    uint8_t fast_int8;
    uint32_t reserved32;
} glyphshell_tensorrt_probe_report;

/* Narrow TensorRT bridge. Implementations catch all C++ exceptions internally. */
glyphshell_runtime_result glyphshell_tensorrt_probe(
    int32_t device_id,
    glyphshell_tensorrt_probe_report* report);

/* Hardware canary: builds, deserializes, and executes a fixed-shape identity engine. */
glyphshell_runtime_result glyphshell_tensorrt_identity_execute(
    int32_t device_id,
    const float* input,
    float* output,
    int32_t element_count);

typedef enum glyphshell_tensorrt_tensor_io_mode {
    GLYPHSHELL_TENSORRT_TENSOR_IO_NONE = 0,
    GLYPHSHELL_TENSORRT_TENSOR_IO_INPUT = 1,
    GLYPHSHELL_TENSORRT_TENSOR_IO_OUTPUT = 2
} glyphshell_tensorrt_tensor_io_mode;

typedef struct glyphshell_tensorrt_engine_info {
    uint32_t struct_size;
    int32_t io_tensor_count;
    int32_t optimization_profile_count;
    int32_t device_id;
    int32_t reserved;
    uint64_t device_memory_bytes;
} glyphshell_tensorrt_engine_info;

typedef struct glyphshell_tensorrt_weight_streaming_info {
    uint32_t struct_size;
    uint32_t reserved32;
    int64_t streamable_weight_bytes;
    int64_t current_budget_bytes;
    int64_t automatic_budget_bytes;
    int64_t scratch_memory_bytes;
} glyphshell_tensorrt_weight_streaming_info;

typedef struct glyphshell_tensorrt_tensor_info {
    uint32_t struct_size;
    int32_t index;
    int32_t io_mode;
    int32_t data_type;
    int32_t rank;
    int64_t dimensions[GLYPHSHELL_TENSORRT_MAX_RANK];
    int32_t bytes_per_component;
    int32_t components_per_element;
    uint8_t shape_inference_io;
    uint8_t reserved8[3];
    uint8_t name_utf8[GLYPHSHELL_TENSORRT_MAX_TENSOR_NAME_BYTES];
} glyphshell_tensorrt_tensor_info;

/* Deserializes an arbitrary TensorRT engine plan. Plan bytes are not retained. */
glyphshell_runtime_result glyphshell_tensorrt_engine_load(
    int32_t device_id,
    const void* plan,
    uint64_t plan_bytes,
    void** engine);
glyphshell_runtime_result glyphshell_tensorrt_engine_free(void* engine);
glyphshell_runtime_result glyphshell_tensorrt_engine_get_info(
    void* engine,
    glyphshell_tensorrt_engine_info* info);
glyphshell_runtime_result glyphshell_tensorrt_engine_get_tensor_info(
    void* engine,
    int32_t tensor_index,
    int32_t profile_index,
    int32_t profile_selector,
    glyphshell_tensorrt_tensor_info* info);
glyphshell_runtime_result glyphshell_tensorrt_engine_get_weight_streaming_info(
    void* engine,
    glyphshell_tensorrt_weight_streaming_info* info);
glyphshell_runtime_result glyphshell_tensorrt_engine_set_weight_streaming_budget_v2(
    void* engine,
    int64_t gpu_memory_budget,
    glyphshell_tensorrt_weight_streaming_info* info);

/* Contexts retain their engine and are reusable across compatible enqueues. */
glyphshell_runtime_result glyphshell_tensorrt_context_create(void* engine, void** context);
glyphshell_runtime_result glyphshell_tensorrt_context_free(void* context);
glyphshell_runtime_result glyphshell_tensorrt_context_set_optimization_profile(
    void* context,
    int32_t profile_index,
    void* cuda_stream);
glyphshell_runtime_result glyphshell_tensorrt_context_set_input_shape(
    void* context,
    const uint8_t* tensor_name_utf8,
    const int64_t* dimensions,
    int32_t rank);
glyphshell_runtime_result glyphshell_tensorrt_context_get_tensor_shape(
    void* context,
    const uint8_t* tensor_name_utf8,
    int64_t* dimensions,
    int32_t capacity,
    int32_t* required_rank);
glyphshell_runtime_result glyphshell_tensorrt_context_set_tensor_address(
    void* context,
    const uint8_t* tensor_name_utf8,
    void* device_address);
glyphshell_runtime_result glyphshell_tensorrt_context_validate_shapes(
    void* context,
    int32_t* unspecified_tensor_count);
glyphshell_runtime_result glyphshell_tensorrt_context_enqueue(
    void* context,
    void* cuda_stream);

typedef struct glyphshell_llama_fixed_buffers {
    void* token;
    void* position;
    void* attention;
    void* logits;
    void* kv;
    uint64_t kv_bytes;
    int32_t attention_int_count;
    int32_t vocabulary_size;
    int32_t maximum_kv_tokens;
    int32_t reserved;
    void* kv_transfer_pinned_arena;
    uint64_t kv_transfer_pinned_bytes;
    uint64_t kv_transfer_arena_generation;
    uint64_t kv_transfer_slot_stride;
    void* required_transfer_stream;
    void* kv_spill_stream;
    uint32_t kv_transfer_slot_count;
    uint32_t kv_transfer_maximum_in_flight;
    uint32_t kv_transfer_maximum_segments;
    uint32_t kv_transfer_alignment;
    uint8_t kv_transfer_enabled;
    uint8_t kv_transfer_pinned;
    uint8_t kv_transfer_strict;
    uint8_t kv_transfer_allow_serialized_fallback;
    uint32_t kv_transfer_reserved;
} glyphshell_llama_fixed_buffers;

typedef struct glyphshell_llama_model_info {
    int32_t vocabulary_size;
    int32_t training_context_tokens;
    int32_t layer_count;
    int32_t applied_gpu_layers;
    int32_t applied_cpu_moe_layers;
    uint8_t fit_disabled;
    uint8_t reserved8[3];
    uint32_t reserved32;
} glyphshell_llama_model_info;

typedef struct glyphshell_llama_graph_report {
    uint64_t capture_count;
    uint64_t replay_count;
    uint8_t model_graph_observed;
    uint8_t reserved8[7];
} glyphshell_llama_graph_report;

typedef struct glyphshell_llama_owned_buffer_report {
    uint32_t struct_size;
    uint32_t version;
    uint64_t host_model_bytes;
    uint64_t host_context_bytes;
    uint64_t host_compute_bytes;
    uint64_t device_model_bytes;
    uint64_t device_context_bytes;
    uint64_t device_compute_bytes;
    uint32_t host_buffer_types;
    uint32_t device_buffer_types;
} glyphshell_llama_owned_buffer_report;

#define GLYPHSHELL_LLAMA_ROUTER_MAX_SELECTED 16

typedef struct glyphshell_llama_router_event {
    uint32_t struct_size;
    int32_t sequence_id;
    int64_t token_index;
    int32_t layer;
    int32_t task_family;
    int32_t phase;
    uint32_t selection_count;
    int32_t selected_experts[GLYPHSHELL_LLAMA_ROUTER_MAX_SELECTED];
    float router_scores[GLYPHSHELL_LLAMA_ROUTER_MAX_SELECTED];
} glyphshell_llama_router_event;

typedef struct glyphshell_llama_moe_cache_stats {
    uint32_t struct_size;
    uint8_t enabled;
    uint8_t automatic;
    uint8_t dormant;
    uint8_t policy_mode;
    uint32_t device_count;
    uint32_t active_device_count;
    uint64_t budget_limit_bytes;
    uint64_t allocated_bytes;
    uint64_t queued_jobs;
    uint64_t queued_bytes;
    uint64_t peak_queued_jobs;
    uint64_t peak_queued_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t fills;
    uint64_t fill_failures;
    uint64_t evictions;
    uint64_t insert_skips;
    uint64_t admission_skips;
    uint64_t dispatch_failures;
    uint64_t collect_failures;
    uint64_t nodes;
    uint64_t collect_calls;
    uint8_t admission_enabled;
    uint8_t thrash_disabled;
    uint16_t reserved16;
    uint32_t thrash_reason_mask;
    uint64_t thrash_disable_events;
    uint64_t graph_replays;
    uint64_t configured_static_experts;
    uint64_t resident_static_slots;
    uint64_t static_pin_eviction_skips;
    uint64_t output_d2h_operations;
    uint64_t output_d2h_bytes;
    uint64_t fused_metadata_h2d_operations;
    uint64_t fused_metadata_h2d_bytes;
    uint64_t host_synchronizations;
    uint64_t scratch_allocation_operations;
    uint64_t scratch_allocation_bytes;
    uint64_t node_allocation_operations;
    uint64_t graph_captures;
    uint64_t fused_reductions;
    uint64_t fused_fallbacks;
    uint64_t plan_admitted;
    uint64_t plan_fallback_used;
    uint64_t planned_scratch_bytes;
    uint64_t descriptor_capacity;
    uint64_t descriptor_in_use;
    uint64_t descriptor_high_water;
    uint64_t descriptor_exhaustions;
    uint64_t planned_pool_bytes;
    uint64_t planned_pinned_staging_bytes;
    uint64_t plan_address_generation;
    uint64_t post_admission_pool_allocations;
    uint64_t planned_pool_count;
    uint64_t planned_route_count;
    uint64_t planned_routes_validated;
    uint64_t planned_graph_bucket_count;
    uint64_t plan_route_mismatches;
    uint64_t plan_graph_mismatches;
    uint64_t fused_pattern_candidates;
    uint64_t fused_eligible_attempts;
    uint64_t fused_feature_disabled_fallbacks;
    uint64_t fused_partial_hit_fallbacks;
    uint64_t fused_auxiliary_fallbacks;
    uint64_t fused_provider_rejections;
    uint64_t fused_execution_failures;
} glyphshell_llama_moe_cache_stats;

typedef enum glyphshell_llama_kv_attention_kind {
    GLYPHSHELL_LLAMA_KV_ATTENTION_FULL = 0,
    GLYPHSHELL_LLAMA_KV_ATTENTION_SLIDING = 1,
    GLYPHSHELL_LLAMA_KV_ATTENTION_LOCAL_CHUNK = 2,
    GLYPHSHELL_LLAMA_KV_ATTENTION_RECURRENT = 3,
    GLYPHSHELL_LLAMA_KV_ATTENTION_CROSS = 4,
    GLYPHSHELL_LLAMA_KV_ATTENTION_NONE = 5
} glyphshell_llama_kv_attention_kind;

typedef struct glyphshell_llama_kv_layer_spec {
    uint32_t struct_size;
    uint32_t layer;
    int32_t attention_kind;
    uint32_t head_count;
    uint32_t kv_head_count;
    uint32_t key_head_dimension;
    uint32_t value_head_dimension;
    uint32_t sliding_window;
    uint8_t persistent_cache;
    uint8_t reserved8[7];
} glyphshell_llama_kv_layer_spec;

typedef struct glyphshell_llama_kv_page_view {
    uint32_t struct_size;
    uint32_t attention_group;
    int32_t attention_kind;
    uint32_t first_layer;
    uint32_t layer_count;
    uint32_t logical_block;
    uint32_t block_tokens;
    uint32_t valid_tokens;
    uint32_t physical_first_cell;
    uint32_t physical_cell_count;
    uint32_t reference_count;
    uint64_t generation;
    uint8_t physical_cells_contiguous;
    uint8_t immutable;
    uint8_t device_resident;
    uint8_t reserved8[5];
} glyphshell_llama_kv_page_view;

typedef enum glyphshell_llama_kv_transfer_state {
    GLYPHSHELL_LLAMA_KV_TRANSFER_DEVICE_TO_HOST = 0,
    GLYPHSHELL_LLAMA_KV_TRANSFER_CPU_RESIDENT = 1,
    GLYPHSHELL_LLAMA_KV_TRANSFER_HOST_TO_DEVICE = 2,
    GLYPHSHELL_LLAMA_KV_TRANSFER_GPU_RESIDENT = 3,
    GLYPHSHELL_LLAMA_KV_TRANSFER_FAILED = 4
} glyphshell_llama_kv_transfer_state;

typedef struct glyphshell_llama_kv_transfer_report {
    uint32_t struct_size;
    uint64_t transfer_id;
    int32_t state;
    int32_t sequence_id;
    int32_t first_position;
    int32_t last_position_exclusive;
    uint32_t block_tokens;
    uint64_t payload_bytes;
    uint8_t complete;
    uint8_t recoverable;
    uint8_t reserved8[6];
    uint64_t pinned_payload_bytes;
    uint64_t pageable_payload_bytes;
    uint64_t serialized_sequence_state_transfers;
    uint32_t transfers_in_flight;
    uint8_t used_serialized_fallback;
    uint8_t reserved_tail[3];
    int32_t fallback_reason;
    uint64_t native_copy_operations;
    uint64_t native_copy_bytes;
    uint64_t event_queries;
    uint64_t event_wait_operations;
    uint64_t transfer_duration_microseconds;
    uint32_t slot_index;
    uint32_t maximum_transfers_in_flight;
    uint32_t peak_transfers_in_flight;
} glyphshell_llama_kv_transfer_report;

/* Narrow llama.cpp bridge. Implementations catch all C++ exceptions internally. */
glyphshell_runtime_result glyphshell_llama_probe(int32_t device_id);
glyphshell_runtime_result glyphshell_llama_model_load(
    const uint8_t* model_path_utf8,
    const uint8_t* options_json_utf8,
    void** model);
glyphshell_runtime_result glyphshell_llama_model_free(void* model);
glyphshell_runtime_result glyphshell_llama_model_get_info(void* model, glyphshell_llama_model_info* info);
glyphshell_runtime_result glyphshell_llama_tokenize(
    void* model,
    const uint8_t* text_utf8,
    int32_t text_bytes,
    int32_t* tokens,
    int32_t capacity,
    uint8_t add_special,
    uint8_t parse_special,
    int32_t* required_count);
glyphshell_runtime_result glyphshell_llama_detokenize(
    void* model,
    const int32_t* tokens,
    int32_t token_count,
    uint8_t* text_utf8,
    int32_t capacity,
    uint8_t remove_special,
    uint8_t unparse_special,
    int32_t* required_bytes);
glyphshell_runtime_result glyphshell_llama_token_is_eog(
    void* model,
    int32_t token,
    uint8_t* is_eog);
glyphshell_runtime_result glyphshell_llama_state_create(
    void* model,
    const glyphshell_llama_fixed_buffers* buffers,
    void* compute_stream,
    void** state);
glyphshell_runtime_result glyphshell_llama_state_free(void* state);
glyphshell_runtime_result glyphshell_llama_state_get_graph_report(void* state, glyphshell_llama_graph_report* report);
glyphshell_runtime_result glyphshell_llama_state_get_owned_buffers(void* state, glyphshell_llama_owned_buffer_report* report);
glyphshell_runtime_result glyphshell_llama_router_configure(
    void* state,
    int32_t task_family,
    uint8_t enabled);
glyphshell_runtime_result glyphshell_llama_router_set_phase(
    void* state,
    int32_t phase);
glyphshell_runtime_result glyphshell_llama_router_events_get(
    void* state,
    glyphshell_llama_router_event* events,
    uint64_t capacity,
    uint64_t* required_count,
    uint8_t clear);
glyphshell_runtime_result glyphshell_llama_moe_cache_stats_get(
    void* state,
    glyphshell_llama_moe_cache_stats* stats);
glyphshell_runtime_result glyphshell_llama_decode_one(
    void* state,
    int32_t token,
    int32_t position,
    int32_t attention_count);
glyphshell_runtime_result glyphshell_llama_decode_one_sequence(
    void* state,
    int32_t sequence_id,
    int32_t token,
    int32_t position,
    int32_t attention_count);
glyphshell_runtime_result glyphshell_llama_sample_greedy(
    void* state,
    int32_t* token);
glyphshell_runtime_result glyphshell_llama_kv_topology_count(
    void* state,
    uint64_t* layer_count);
glyphshell_runtime_result glyphshell_llama_kv_topology_get(
    void* state,
    glyphshell_llama_kv_layer_spec* layers,
    uint64_t capacity,
    uint64_t* required_count);
glyphshell_runtime_result glyphshell_llama_kv_page_count(
    void* state,
    int32_t sequence_id,
    uint32_t block_tokens,
    uint64_t* page_count);
glyphshell_runtime_result glyphshell_llama_kv_page_get(
    void* state,
    int32_t sequence_id,
    uint32_t block_tokens,
    glyphshell_llama_kv_page_view* pages,
    uint64_t capacity,
    uint64_t* required_count);
glyphshell_runtime_result glyphshell_llama_kv_branch(
    void* state,
    int32_t source_sequence_id,
    int32_t destination_sequence_id,
    int32_t first_position,
    int32_t last_position_exclusive);
glyphshell_runtime_result glyphshell_llama_kv_rewind(
    void* state,
    int32_t sequence_id,
    int32_t new_token_count);
glyphshell_runtime_result glyphshell_llama_kv_offload_begin(
    void* state,
    int32_t sequence_id,
    int32_t scratch_sequence_id,
    int32_t first_position,
    int32_t last_position_exclusive,
    uint32_t block_tokens,
    uint64_t* transfer_id);
glyphshell_runtime_result glyphshell_llama_kv_promote_begin(
    void* state,
    uint64_t transfer_id,
    int32_t destination_sequence_id,
    int32_t scratch_sequence_id);
glyphshell_runtime_result glyphshell_llama_kv_transfer_poll(
    void* state,
    uint64_t transfer_id,
    glyphshell_llama_kv_transfer_report* report);
glyphshell_runtime_result glyphshell_llama_kv_transfer_release(
    void* state,
    uint64_t transfer_id);
glyphshell_runtime_result glyphshell_llama_kv_transfer_cancel(
    void* state,
    uint64_t transfer_id);
glyphshell_runtime_result glyphshell_llama_kv_transfer_fail_next(
    void* state,
    int32_t failure_point);
glyphshell_runtime_result glyphshell_llama_cancel(void* state);
glyphshell_runtime_result glyphshell_llama_snapshot_size(void* state, uint64_t* bytes);
glyphshell_runtime_result glyphshell_llama_snapshot(void* state, void* destination, uint64_t capacity, uint64_t* written);
glyphshell_runtime_result glyphshell_llama_restore(void* state, const void* source, uint64_t bytes, int64_t token_position);

#ifdef __cplusplus
}
#endif

#endif
