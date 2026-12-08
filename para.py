"""Portable S57.30 package: causal threshold history, original reward coefficients."""
from pathlib import Path as _ConfigPath
import numpy as np
_CONFIG_DIR = _ConfigPath(__file__).resolve().parent

nodes = ['ts-admin-basic-info-service', 'ts-admin-order-service', 'ts-admin-route-service', 
         'ts-admin-travel-service', 'ts-admin-user-service', 'ts-assurance-service', 'ts-auth-service', 
         'ts-avatar-service', 'ts-basic-service', 'ts-cancel-service', 'ts-config-service',
         'ts-consign-price-service', 'ts-consign-service', 'ts-contacts-service', 
         'ts-execute-service', 'ts-food-map-service', 'ts-food-service', 'ts-inside-payment-service', 
         'ts-news-service', 'ts-notification-service', 'ts-order-other-service', 'ts-order-service', 
         'ts-payment-service', 'ts-preserve-other-service', 'ts-preserve-service', 'ts-price-service', 
         'ts-rebook-service', 'ts-route-plan-service', 'ts-route-service', 'ts-seat-service', 
         'ts-security-service', 'ts-station-service', 'ts-ticket-office-service', 'ts-ticketinfo-service', 
         'ts-train-service', 'ts-travel-plan-service', 'ts-travel-service', 'ts-travel2-service', 
         'ts-user-service', 'ts-verification-code-service', 'ts-voucher-service', 'ts-ui-dashboard', 
         'ts-assurance-mongo', 'ts-auth-mongo', 'ts-config-mongo', 'ts-consign-mongo', 'ts-consign-price-mongo', 
         'ts-contacts-mongo', 'ts-food-map-mongo', 'ts-food-mongo', 'ts-inside-payment-mongo', 'ts-order-mongo', 
         'ts-order-other-mongo', 'ts-payment-mongo', 'ts-price-mongo', 'ts-route-mongo', 'ts-security-mongo', 
         'ts-station-mongo', 'ts-ticket-office-mongo', 'ts-train-mongo', 'ts-travel-mongo', 'ts-travel2-mongo', 
         'ts-user-mongo', 'ts-voucher-mysql']




feature_types = [
    "2XX-istio_requests_total-istio_requests_total",
    "CPU-container_cpu_usage_seconds_total-container_spec_cpu_quota",
    "MEM-container_memory_working_set_bytes-container_spec_memory_limit_bytes",
    "TCP-istio_tcp_connections_closed_total-istio_tcp_connections_opened_total",

    "container_blkio_device_usage_total",
    "container_cpu_cfs_periods_total",
    "container_cpu_cfs_throttled_periods_total",
    "container_cpu_cfs_throttled_seconds_total",
    "container_cpu_user_seconds_total",
    "container_file_descriptors",
    "container_fs_io_time_weighted_seconds_total",
    "container_fs_usage_bytes",

    "container_memory_cache",
    "container_memory_failcnt",
    "container_memory_failures_total",
    "container_memory_mapped_file",
    "container_memory_max_usage_bytes",
    "container_memory_rss",
    "container_memory_swap",
    "container_memory_working_set_bytes",

    "container_network_receive_errors_total",
    "container_network_receive_packets_dropped_total",
    "container_network_receive_packets_total",
    "container_network_transmit_bytes_total",
    "container_network_transmit_errors_total",
    "container_network_transmit_packets_dropped_total",
    "container_network_transmit_packets_total",

    "container_spec_cpu_period",
    "container_spec_cpu_quota",
    "container_spec_cpu_shares",
    "container_spec_memory_limit_bytes",
    "container_spec_memory_reservation_limit_bytes",
    "container_spec_memory_swap_limit_bytes",
    "container_start_time_seconds",

    "envoy_cluster_upstream_cx_active",
    "istio_request_duration_milliseconds_sum",
    "pod-request-bytes-PD",
    "pod-response_bytes-PD",
    "pod-tcp-received-bytes-PD",
    "pod-tcp-sent-bytes-PD",

    "rate-container_blkio_device_usage_total",
    "rate-container_fs_io_time_seconds_total",
    "rate-container_fs_reads_bytes_total",
    "rate-container_fs_reads_total+rate-container_fs_writes_total",
    "rate-container_fs_reads_total",
    "rate-container_fs_usage_bytes",
    "rate-container_fs_writes_bytes_total",
    "rate-container_network_receive_bytes_total",
    "rate-container_network_receive_packets_total",
    "rate-container_network_transmit_packets_total",
    "rate-envoy_cluster_upstream_cx_total",
    "rate-istio_request_duration_milliseconds_bucket"
]
num_nodes = len(nodes)  #64
num_dims =len(feature_types)#52
feat_dim =len(feature_types)
In_dim = 2 * num_dims
Out_dim = num_dims
hidden_dim = 64
n_states = num_nodes * num_dims
n_actions = num_nodes
feature_states = n_states
feature_actions = num_dims



edge_pairs = [('ts-admin-basic-info-service', 'ts-config-service'), ('ts-admin-basic-info-service', 'ts-contacts-service'), 
              ('ts-admin-basic-info-service', 'ts-price-service'), ('ts-admin-basic-info-service', 'ts-station-service'), 
              ('ts-admin-basic-info-service', 'ts-train-service'), ('ts-admin-order-service', 'ts-order-other-service'), 
              ('ts-admin-order-service', 'ts-order-service'), ('ts-admin-route-service', 'ts-route-service'), 
              ('ts-admin-travel-service', 'ts-travel-service'), ('ts-admin-travel-service', 'ts-travel2-service'), 
              ('ts-admin-user-service', 'ts-user-service'), ('ts-auth-service', 'ts-verification-code-service'), 
              ('ts-basic-service', 'ts-station-service'), ('ts-consign-service', 'ts-consign-price-service'), 
              ('ts-food-service', 'ts-food-map-service'), ('ts-food-service', 'ts-station-service'), 
              ('ts-food-service', 'ts-travel-service'), ('ts-order-other-service', 'ts-station-service'), 
              ('ts-order-service', 'ts-station-service'), ('ts-ticketinfo-service', 'ts-basic-service'), 
              ('ts-travel-service', 'ts-route-service'), ('ts-travel-service', 'ts-ticketinfo-service'), 
              ('ts-travel2-service', 'ts-route-service'), ('ts-travel2-service', 'ts-ticketinfo-service'), 
              ('ts-travel2-service', 'ts-train-service'), ('ts-user-service', 'ts-auth-service'), 
              ('ts-ui-dashboard', 'ts-admin-basic-info-service'), ('ts-ui-dashboard', 'ts-admin-order-service'),
              ('ts-ui-dashboard', 'ts-admin-route-service'), ('ts-ui-dashboard', 'ts-admin-travel-service'), 
              ('ts-ui-dashboard', 'ts-admin-user-service'), ('ts-ui-dashboard', 'ts-auth-service'), 
              ('ts-ui-dashboard', 'ts-consign-service'), ('ts-ui-dashboard', 'ts-contacts-service'), 
              ('ts-ui-dashboard', 'ts-food-service'), ('ts-ui-dashboard', 'ts-order-other-service'), 
              ('ts-ui-dashboard', 'ts-order-service'), ('ts-ui-dashboard', 'ts-travel-service'), 
              ('ts-ui-dashboard', 'ts-travel2-service'), ('ts-ui-dashboard', 'ts-verification-code-service'),
              ('ts-assurance-service', 'ts-assurance-mongo'), ('ts-auth-service', 'ts-auth-mongo'), 
              ('ts-config-service', 'ts-config-mongo'), ('ts-consign-price-service', 'ts-consign-price-mongo'), 
              ('ts-consign-service', 'ts-consign-mongo'), ('ts-contacts-service', 'ts-contacts-mongo'), 
              ('ts-food-map-service', 'ts-food-map-mongo'), ('ts-food-service', 'ts-food-mongo'), 
              ('ts-inside-payment-service', 'ts-inside-payment-mongo'), ('ts-order-other-service', 'ts-order-other-mongo'),
              ('ts-order-service', 'ts-order-mongo'), ('ts-payment-service', 'ts-payment-mongo'), 
              ('ts-price-service', 'ts-price-mongo'), ('ts-route-service', 'ts-route-mongo'), 
              ('ts-security-service', 'ts-security-mongo'), ('ts-station-service', 'ts-station-mongo'), 
              ('ts-ticket-office-service', 'ts-ticket-office-mongo'), ('ts-train-service', 'ts-train-mongo'),
              ('ts-travel-service', 'ts-travel-mongo'), ('ts-travel2-service', 'ts-travel2-mongo'), 
              ('ts-user-service', 'ts-user-mongo'), ('ts-voucher-service', 'ts-voucher-mysql')]

# 服务名称 -> 节点编号
node_to_id = {
    name: i for i, name in enumerate(nodes)
}
#指标名称->指标编号
feature_to_id = {
    name: i for i, name in enumerate(feature_types)
}

# 转换为节点编号形式
edges = [
    [node_to_id[src], node_to_id[dst]]
    for src, dst in edge_pairs
]


# Effective parameters; selected endpoint and replay/reward differences are below.
ROOT = _CONFIG_DIR
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CSV_PATH = DATA_DIR / "metrics_unlabel.csv"
SOURCE_EVENT_MAPPING_PATH = DATA_DIR / "event_label_mapping.csv"
EVENT_MAPPING_PATH = SOURCE_EVENT_MAPPING_PATH
LOCAL_EVENT_MAPPING_PATH = DATA_DIR / "event_label_mapping.csv"
COLD_START_NPZ_PATH = str(DATA_DIR / "cold_start.npz")
IGAT_MODEL_PATH = ROOT / "models" / "igat_full61.pt"
HRL_MODEL_PATH = ROOT / "models" / "hrl_alpha0p2.pt"
TRAIN_CACHE = DATA_DIR / "train.npz"
S_CACHE = DATA_DIR / "test_single.npz"
M_CACHE = DATA_DIR / "test_multi.npz"
SEED = 42
IGAT_EPOCHS = 19
IGAT_LEARNING_RATE = 0.001
IGAT_GRAD_CLIP = 1.0
IGAT_SIGNAL_LAMBDA = 5.0
HRL_TRAIN_PASSES = 25
MAX_INTERVENTION_STEPS = 10
DQN_LEARNING_RATE = 0.001
GAMMA = 0.1
REPLAY_CAPACITY = 5000
min_size = 1000
batch_size = 64
ENV_BATCH_SIZE = 32
TARGET_UPDATE = 200
DQN_GRAD_CLIP = 5.0
WEIGHT_DECAY = 1e-4
EXPLORATION_START = 0.9
EXPLORATION_END = 0.1
RECOVERED_WEIGHT = 0.2
SERVICE_CREDIT = 10.0
INTERVENTION_COST = 1
GOODNESS_WEIGHT = 1
SERVICE_ROOT_PAIR_BONUS = 10
METRIC_MATCH_REWARD = 0.5
METRIC_MISMATCH_PENALTY = 5.0
METRIC_ROOT_PAIR_BONUS = 5
REWARD_SCHEME = "service_credit"
CANDIDATES = "initial_callees"
HISTORY_WINDOW = 30
MAD_THRESHOLD_COEFFICIENT = 3.0
MEM_MAD_THRESHOLD_COEFFICIENT = 6.0
MAD_NORMAL_CONSISTENCY = 1.4826
with np.load(COLD_START_NPZ_PATH, allow_pickle=False) as cold:
    if cold["nodes"].tolist() != nodes or cold["feature_types"].tolist() != feature_types:
        raise ValueError("Cold-start ordering mismatch")
    baseline_np = cold["baseline_np"].copy()
    thresholds_np = cold["thresholds_np"].copy()
    mad_np = cold["mad_np"].copy()
    sample_count_np = cold["sample_count_np"].copy()
    COLD_START_WINDOW_START = str(cold["window_start"])
    COLD_START_WINDOW_END = str(cold["window_end"])
num_edges = len(edges)
assert (num_nodes,num_dims,In_dim,Out_dim,n_states,n_actions,feature_actions)==(64,52,104,52,3328,64,52)

# Packaged selected endpoint: all differences are explicit here.
BUNDLE_NAME = 'S50.95'
POST_ROOT_LABEL_WEIGHT = 1.0
REPLAY_FIRST_STEP_QUOTA = 32
REPLAY_SAMPLING = '50% initial-step transitions +50% all other eligible transitions; no root-label-based sampling'
SUPPLEMENT_MIN_SERVICES = 10
IGAT_OUTPUT_THRESHOLD = 0.5
IGAT_LBFGS_OUTER_STEPS = 200
IGAT_LBFGS_MAX_ITER = 5
IGAT_LBFGS_MAX_EVAL = 10
IGAT_LBFGS_LR = 0.5
IGAT_LBFGS_HISTORY_SIZE = 20
IGAT_LBFGS_LINE_SEARCH = "strong_wolfe"
TRAINING_CONFIG = {'name': 'IGAT_optimizer_lbfgs', 'scheme': 'service_credit', 'candidates': 'initial_callees', 'passes': 25, 'gamma': 0.1, 'max_steps': 10, 'replay_capacity': 5000, 'seed': 42, 'learning_rate': 0.001, 'batch_size': 64, 'warmup': 1000, 'state_shape': [64, 52], 'metric_context_separate': True, 'metric_network': 'ContextMetricQ', 'service_network': 'ContextServiceQ', 'replay_sampling': '50% initial-step transitions +50% all other eligible transitions; no root-label-based sampling', 'training_event_ids': ['S-0501-01', 'S-0501-02', 'S-0501-04', 'S-0501-09', 'S-0501-13', 'S-0501-14', 'S-0501-16', 'S-0505-01', 'S-0505-03', 'S-0505-04', 'S-0505-05', 'S-0505-06', 'S-0505-08', 'S-0505-09', 'S-0505-10', 'S-0505-11', 'S-0505-12', 'S-0505-13', 'S-0505-14', 'S-0505-15', 'S-0505-16', 'S-0510-01', 'S-0510-02', 'S-0510-03', 'S-0510-04', 'S-0510-05', 'S-0510-06', 'S-0510-07', 'S-0510-08', 'S-0510-09', 'S-0510-10', 'S-0510-11', 'S-0510-12', 'S-0510-13', 'S-0510-14', 'S-0510-17', 'S-0510-18', 'S-0510-19', 'S-0510-22', 'S-0510-23', 'S-0510-24', 'S-0510-25', 'S-0510-33', 'S-0510-34', 'S-0510-37', 'S-0511-02', 'S-0511-03', 'S-0512-01', 'S-0512-02', 'S-0512-05', 'S-0512-06', 'S-0512-07', 'S-0512-08', 'S-0512-09', 'S-0512-10', 'S-0512-11', 'S-0512-13', 'S-0512-14', 'S-0515-01', 'S-0515-03', 'S-0517-01'], 'objective': 'two-agent multistep hierarchical TD only', 'selection': 'fixed final epoch; no formal test loaded during training', 'paper_reward_coefficients': {'CV1': 1, 'CV2': 1, 'CV3': 1, 'CV4': 10, 'CM1': 0.5, 'CM2': 5, 'CM3': 5}, 'extra_service_credit': 10.0, 'recovered_weight': 0.2, 'mem_mad_threshold_coefficient': 6.0, 'igat_optimization': {'initial': 'same epoch19 weights', 'outer_steps': 200, 'max_iter': 5, 'max_eval': 10, 'lr': 0.5, 'history_size': 20, 'line_search_fn': 'strong_wolfe', 'grad_clip': None}}

# Unified paper-core experiment. All active paper coefficients stay positive.
INTERVENTION_COST=0.1
RECOVERED_WEIGHT=0.1
GOODNESS_WEIGHT=0.1
SERVICE_ROOT_PAIR_BONUS=5.0
METRIC_MATCH_REWARD=0.5
METRIC_MISMATCH_PENALTY=10.0
METRIC_ROOT_PAIR_BONUS=0.1
SERVICE_CREDIT=10.0
BUNDLE_NAME='S_hist_graph_combo'
POST_ROOT_LABEL_WEIGHT=1.0
POST_ROOT_EXTRA_SERVICE_WEIGHT=1.0
REPLAY_FIRST_STEP_QUOTA=32
REPLAY_SAMPLING='50% initial-step transitions +50% all other eligible transitions; no root-label-based sampling'
REWARD_PARAMETER_KEYS=['INTERVENTION_COST', 'RECOVERED_WEIGHT', 'GOODNESS_WEIGHT', 'SERVICE_ROOT_PAIR_BONUS', 'METRIC_MATCH_REWARD', 'METRIC_MISMATCH_PENALTY', 'METRIC_ROOT_PAIR_BONUS', 'SERVICE_CREDIT']
TRAINING_CONFIG.update(name=BUNDLE_NAME,replay_sampling=REPLAY_SAMPLING,replay_first_step_quota=REPLAY_FIRST_STEP_QUOTA,post_root_label_weight=1.,post_root_extra_service_weight=POST_ROOT_EXTRA_SERVICE_WEIGHT,effective_reward_parameters={k:float(globals()[k]) for k in REWARD_PARAMETER_KEYS},paper_core_all_terms_constant=True)
TRAINING_CONFIG['paper_reward_coefficients']=dict(CV1=INTERVENTION_COST,CV2=RECOVERED_WEIGHT,CV3=GOODNESS_WEIGHT,CV4=SERVICE_ROOT_PAIR_BONUS,CM1=METRIC_MATCH_REWARD,CM2=METRIC_MISMATCH_PENALTY,CM3=METRIC_ROOT_PAIR_BONUS)

# Explicit default for checkpoints trained with the identical delta=1 update.
if 'TD_HUBER_DELTA' not in globals(): TD_HUBER_DELTA=1.0
TRAINING_CONFIG['td_huber_delta']=TD_HUBER_DELTA

# Fixed q90 anomaly threshold floor fit on training-side normal observations.
from hashlib import sha256
NORMAL_DEVIATION_FLOOR_PATH = DATA_DIR / 'normal_deviation_floor.npz'
TRAINING_CONFIG.update(
    anomaly_detection='MAD3_MEM6_max_training_normal_deviation_floor',
    normal_floor_sha256=sha256(NORMAL_DEVIATION_FLOOR_PATH.read_bytes()).hexdigest(),
)

HISTORICAL_THRESHOLD_PATH = DATA_DIR / 'historical_threshold.npz'
TRAINING_CONFIG.update(anomaly_detection='eq8_screened_fault_history_with_q90_fallback',
                       historical_threshold_sha256=sha256(HISTORICAL_THRESHOLD_PATH.read_bytes()).hexdigest())

CAUSAL_DETECTOR_PATH = DATA_DIR / 'causal_detector.npz'
TRAINING_CONFIG.update(anomaly_detection='causal_training_history_eq8_q90',causal_detector_sha256=sha256(CAUSAL_DETECTOR_PATH.read_bytes()).hexdigest(),confirmation='training_event_end_only_no_formal_updates')
