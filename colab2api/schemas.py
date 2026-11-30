"""Canonical Pydantic v2 schemas for Colab2API (v2.1+ Schema v2)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


AuthProviderType = Literal["oauth2", "adc"]
AccountStatus = Literal["active", "error", "offline", "unconfigured"]
TokenStatus = Literal["valid", "expiring_soon", "expired", "reauth_required", "unlinked"]
NodeSource = Literal["colab", "manual"]
NodeStatus = Literal[
    "idle",
    "provisioning",
    "installing",
    "downloading",
    "starting",
    "online",
    "stopping",
    "stopped",
    "offline",
    "error",
]
BackendType = Literal["comfyui", "qwen_http", "openai_http", "video_http"]
TunnelMode = Literal["cloudflared_quick", "cloudflared_named", "colab_proxy", "ssh_tunnel"]
CircuitState = Literal["closed", "open", "half_open"]
RoutingStrategy = Literal[
    "least-busy",
    "round-robin",
    "weighted-priority",
    "fill-first",
    "sticky-session",
]
MatchType = Literal["exact", "prefix", "wildcard"]
WebhookProvider = Literal["feishu", "slack", "discord", "generic"]
WebhookEventType = Literal[
    "deploy_succeeded",
    "deploy_failed",
    "node_offline",
    "circuit_open",
    "low_cu_balance",
    "orphan_detected",
    "auto_idle_stopped",
    "task_failed",
]
WEBHOOK_EVENT_TYPES = (
    "deploy_succeeded",
    "deploy_failed",
    "node_offline",
    "circuit_open",
    "low_cu_balance",
    "orphan_detected",
    "auto_idle_stopped",
    "task_failed",
)
GpuTier = Literal["G4", "L4", "A100", "H100", "T4", "V5E1", "V6E1", "CPU"]
RecipeId = Literal["minimax-h3", "qwen-image-2.1", "comfyui-base", "flux-2", "vllm-openai"]
JobType = Literal["video", "image", "image_edit", "chat"]
JobStatus = Literal[
    "queued",
    "uploading",
    "running",
    "downloading",
    "completed",
    "failed",
    "cancelled",
]


# ---------------------------------------------------------------------------
# GPU & Recipe Catalog Schemas
# ---------------------------------------------------------------------------


class GpuOption(BaseModel):
    id: str
    name: str
    vram_gb: int
    ram_gb: int
    estimated_cu_per_hr: float
    supports_high_mem: bool = True
    description: str = ""


class RecipeModelInfo(BaseModel):
    id: str
    name: str
    kind: Literal["video", "image", "image_edit", "workflow", "chat"] = "video"
    description: str = ""


class RecipeSpec(BaseModel):
    id: str
    name: str
    short_description: str
    description: str
    backend_type: str = "comfyui"  # "comfyui" | "qwen_http" | "openai_http" | "video_http"
    category: str = "video"  # "video" | "image" | "general" | "llm"
    recommended_gpu: str = "G4"
    supported_gpus: List[str] = Field(default_factory=list)
    min_vram_gb: int = 16
    disk_required_gb: int = 20
    estimated_deploy_minutes: int = 5
    estimated_cu_per_hr: float = 2.0
    default_port: int = 8188
    models: List[str] = Field(default_factory=list)
    model_details: List[RecipeModelInfo] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    default_config: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Account, OAuth Vault & Orphan Session Schemas
# ---------------------------------------------------------------------------


class OrphanSession(BaseModel):
    endpoint: str
    accelerator: str = "NONE"
    hardware_label: str = "CPU"
    variant: str = "DEFAULT"
    machine_shape: str = "STANDARD"
    account_id: str = ""
    tracked_node_id: Optional[str] = None
    is_orphan: bool = True
    proxy_url: Optional[str] = None
    proxy_token_expires_at: Optional[str] = None


class AccountCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: Optional[str] = None
    auth_provider: str = "oauth2"
    oauth_config_path: Optional[str] = None
    adc_credentials_path: Optional[str] = None
    token_vault_path: Optional[str] = None
    proxy_url: Optional[str] = None
    cu_alert_threshold: float = 20.0
    group_id: str = "default"
    weight: int = 100
    notes: str = ""
    is_default: bool = False


class AccountUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    auth_provider: Optional[str] = None
    oauth_config_path: Optional[str] = None
    adc_credentials_path: Optional[str] = None
    proxy_url: Optional[str] = None
    cu_alert_threshold: Optional[float] = None
    group_id: Optional[str] = None
    weight: Optional[int] = None
    cooldown_until: Optional[str] = None
    is_default: Optional[bool] = None
    notes: Optional[str] = None


class AccountRecord(BaseModel):
    id: str
    name: str
    email: str = ""
    auth_provider: str = "oauth2"
    oauth_config_path: Optional[str] = None
    adc_credentials_path: Optional[str] = None
    token_vault_path: Optional[str] = None
    token_expires_at: Optional[str] = None
    token_scopes: List[str] = Field(default_factory=list)
    token_status: str = "unlinked"  # valid | expiring_soon | expired | reauth_required | unlinked
    proxy_url: Optional[str] = None
    cu_alert_threshold: float = 20.0
    group_id: str = "default"
    weight: int = 100
    cooldown_until: Optional[str] = None
    status: str = "active"
    balance_cu: Optional[float] = None
    usage_rate_cu_hr: float = 0.0
    active_assignments: int = 0
    orphan_sessions: List[OrphanSession] = Field(default_factory=list)
    is_default: bool = False
    notes: str = ""
    last_error: Optional[str] = None
    last_synced_at: Optional[str] = None
    created_at: str
    updated_at: str


class OAuthStartRequest(BaseModel):
    mode: Literal["remote", "loopback"] = "remote"
    redirect_uri: Optional[str] = None
    client_oauth_config_path: Optional[str] = None
    account_id: Optional[str] = None


class OAuthStartResponse(BaseModel):
    state: str
    auth_url: str
    redirect_uri: str
    mode: str = "remote"
    expires_in_sec: int = 900


class OAuthCompleteRequest(BaseModel):
    state: str = Field(..., min_length=4)
    code: str = Field(..., min_length=4)
    account_id: Optional[str] = None
    name: Optional[str] = None
    notes: str = ""
    proxy_url: Optional[str] = None
    group_id: str = "default"
    is_default: bool = False


class AccountImportJsonRequest(BaseModel):
    name: Optional[str] = None
    account_id: Optional[str] = None
    credentials_json: Union[str, Dict[str, Any]]
    auth_provider: str = "oauth2"
    notes: str = ""
    proxy_url: Optional[str] = None
    group_id: str = "default"
    is_default: bool = False


class AccountImportKeyringRequest(BaseModel):
    account_id: Optional[str] = None
    name: Optional[str] = None
    notes: str = ""
    proxy_url: Optional[str] = None
    group_id: str = "default"
    is_default: bool = False


class AdoptSessionRequest(BaseModel):
    endpoint: str
    name: Optional[str] = None
    recipe_id: str = "minimax-h3"
    public_url: Optional[str] = None
    auto_idle_minutes: int = 30


class UnassignSessionRequest(BaseModel):
    endpoint: str


# ---------------------------------------------------------------------------
# Node / Channel & Remote VM Ops Schemas
# ---------------------------------------------------------------------------


class NodeCreate(BaseModel):
    name: Optional[str] = None
    account_id: Optional[str] = None
    recipe_id: str = "minimax-h3"
    gpu_tier: str = "G4"
    high_mem: bool = False
    auto_idle_minutes: int = 30
    priority: int = 10
    weight: int = 100
    max_concurrency: int = 1
    group_id: str = "default"
    tags: List[str] = Field(default_factory=list)
    tunnel_mode: str = "cloudflared_quick"
    drive_cache_enabled: bool = False
    wake_on_demand: bool = False
    auto_deploy: bool = True
    allow_vram_overflow: bool = False
    models: Optional[List[str]] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)


class ManualNodeCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    public_url: str = Field(..., min_length=8)
    recipe_id: str = "minimax-h3"
    backend_type: Optional[str] = None
    gpu_tier: str = "G4"
    models: Optional[List[str]] = None
    priority: int = 10
    weight: int = 100
    max_concurrency: int = 1
    group_id: str = "default"
    tags: List[str] = Field(default_factory=list)
    auto_idle_minutes: int = 0
    auth_token: Optional[str] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)


class NodeUpdate(BaseModel):
    name: Optional[str] = None
    account_id: Optional[str] = None
    gpu_tier: Optional[str] = None
    high_mem: Optional[bool] = None
    fallback_gpus: Optional[List[str]] = None
    queue_wait_minutes: Optional[int] = Field(default=None, ge=0, le=120)
    public_url: Optional[str] = None
    base_url: Optional[str] = None
    auto_idle_minutes: Optional[int] = None
    priority: Optional[int] = None
    weight: Optional[int] = None
    max_concurrency: Optional[int] = None
    group_id: Optional[str] = None
    tags: Optional[List[str]] = None
    tunnel_mode: Optional[str] = None
    drive_cache_enabled: Optional[bool] = None
    circuit_state: Optional[str] = None
    cooldown_until: Optional[str] = None
    wake_on_demand: Optional[bool] = None
    models: Optional[List[str]] = None
    extra_config: Optional[Dict[str, Any]] = None


class NodeDeployRequest(BaseModel):
    gpu_tier: Optional[str] = None
    high_mem: Optional[bool] = None
    account_id: Optional[str] = None
    fallback_gpus: Optional[List[str]] = None
    queue_wait_minutes: Optional[int] = Field(default=None, ge=0, le=120)


class NodeRecord(BaseModel):
    id: str
    name: str
    source: str = "colab"  # "colab" | "manual"
    account_id: Optional[str] = None
    recipe_id: str = "minimax-h3"
    backend_type: str = "comfyui"  # "comfyui" | "qwen_http" | "openai_http" | "video_http"
    gpu_tier: str = "G4"
    high_mem: bool = False
    status: str = "stopped"
    stage: str = ""
    public_url: Optional[str] = None
    colab_session_name: Optional[str] = None
    colab_config_path: Optional[str] = None
    colab_endpoint: Optional[str] = None
    models: List[str] = Field(default_factory=list)
    priority: int = 10
    weight: int = 100
    max_concurrency: int = 1
    group_id: str = "default"
    tags: List[str] = Field(default_factory=list)
    tunnel_mode: str = "cloudflared_quick"
    proxy_url: Optional[str] = None
    proxy_token_expires_at: Optional[str] = None
    drive_cache_enabled: bool = False
    circuit_state: str = "closed"
    cooldown_until: Optional[str] = None
    wake_on_demand: bool = False
    pending_drive_auth_url: Optional[str] = None
    auto_idle_minutes: int = 30
    queue_running: int = 0
    queue_pending: int = 0
    gpu_name: Optional[str] = None
    vram_total_gb: float = 0.0
    vram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_used_gb: float = 0.0
    consecutive_failures: int = 0
    error_message: Optional[str] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)
    started_at: Optional[str] = None
    last_used_at: Optional[str] = None
    last_health_at: Optional[str] = None
    created_at: str
    updated_at: str


class NodeLogEntry(BaseModel):
    ts: str
    level: str = "info"
    stage: str = ""
    message: str


class NodeExecRequest(BaseModel):
    code: str = Field(..., min_length=1)
    shell: bool = False
    timeout: int = Field(default=120, ge=1, le=1800)
    env: Optional[Dict[str, str]] = None


class NodeExecResponse(BaseModel):
    ok: bool = True
    node_id: str = ""
    shell: bool = False
    stdout: str = ""
    stderr: str = ""
    traceback: Optional[str] = None
    exit_code: int = 0
    elapsed_ms: float = 0.0


class RemoteFileEntry(BaseModel):
    name: str
    path: str
    type: str = "file"  # "file" | "directory" | "notebook"
    size: Optional[int] = None
    mimetype: Optional[str] = None
    last_modified: Optional[str] = None
    created: Optional[str] = None
    writable: bool = True


class SshInfoResponse(BaseModel):
    node_id: str
    endpoint: Optional[str] = None
    proxy_url: Optional[str] = None
    proxy_token_expires_at: Optional[str] = None
    proxy_token_ttl_sec: Optional[int] = None
    remote_port: int = 8188
    local_port: int = 18188
    key_path: str = ""
    pubkey_path: str = ""
    pubkey_type: str = "ssh-ed25519"
    ssh_command: str = ""
    ssh_config_snippet: str = ""
    bridge_command: str = ""
    colab_url: Optional[str] = None
    supported: bool = True
    notes: str = ""


class DriveConsentRequest(BaseModel):
    approved: bool = True


# ---------------------------------------------------------------------------
# API Key Schemas
# ---------------------------------------------------------------------------


class ApiKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    allowed_models: List[str] = Field(default_factory=list)
    quota_limit: Optional[int] = None
    rpm_limit: int = 0
    max_concurrency: int = 0
    expires_at: Optional[str] = None
    allow_ips: List[str] = Field(default_factory=list)
    group_id: str = "default"
    enabled: bool = True
    notes: str = ""


class ApiKeyUpdate(BaseModel):
    name: Optional[str] = None
    enabled: Optional[bool] = None
    allowed_models: Optional[List[str]] = None
    quota_limit: Optional[int] = None
    rpm_limit: Optional[int] = None
    max_concurrency: Optional[int] = None
    expires_at: Optional[str] = None
    allow_ips: Optional[List[str]] = None
    group_id: Optional[str] = None
    notes: Optional[str] = None


class ApiKeyRecord(BaseModel):
    id: str
    name: str
    key: str
    key_prefix: str
    enabled: bool = True
    allowed_models: List[str] = Field(default_factory=list)
    quota_limit: Optional[int] = None
    quota_used: int = 0
    total_requests: int = 0
    rpm_limit: int = 0
    max_concurrency: int = 0
    expires_at: Optional[str] = None
    allow_ips: List[str] = Field(default_factory=list)
    group_id: str = "default"
    notes: str = ""
    last_used_at: Optional[str] = None
    created_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# Job & Request Log Schemas
# ---------------------------------------------------------------------------


class JobRecord(BaseModel):
    id: str
    job_type: str = "video"  # "video" | "image" | "image_edit"
    model: str = "minimax-h3"
    node_id: Optional[str] = None
    api_key_id: Optional[str] = None
    status: str = "queued"
    stage: str = ""
    prompt: str = ""
    mode: str = "t2v"
    precision: str = "bf16"
    speed: str = "turbo_8"
    width: int = 1344
    height: int = 768
    duration: Optional[float] = None
    frames: Optional[int] = None
    step: int = 0
    total_steps: int = 8
    progress_pct: int = 0
    sec_per_step: Optional[float] = None
    eta_sec: Optional[float] = None
    elapsed_sec: float = 0.0
    seed: Optional[int] = None
    prompt_id: Optional[str] = None
    filename: Optional[str] = None
    output_url: Optional[str] = None
    video_url: Optional[str] = None
    image_urls: List[str] = Field(default_factory=list)
    file_size_mb: Optional[float] = None
    error: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class RequestLogCreate(BaseModel):
    api_key_id: Optional[str] = None
    api_key_name: Optional[str] = None
    node_id: Optional[str] = None
    node_name: Optional[str] = None
    endpoint: str
    method: str = "POST"
    model: Optional[str] = None
    status_code: int = 200
    latency_ms: float = 0.0
    error_detail: Optional[str] = None
    client_ip: Optional[str] = None
    request_meta: Dict[str, Any] = Field(default_factory=dict)


class RequestLogRecord(BaseModel):
    id: int
    api_key_id: Optional[str] = None
    api_key_name: Optional[str] = None
    node_id: Optional[str] = None
    node_name: Optional[str] = None
    endpoint: str
    method: str = "POST"
    model: Optional[str] = None
    status_code: int = 200
    latency_ms: float = 0.0
    error_detail: Optional[str] = None
    client_ip: Optional[str] = None
    request_meta: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


# ---------------------------------------------------------------------------
# Round 2 & 3 Schema-Ready Models (Groups, Mappings, Tasks, Webhooks, Metrics, Studio)
# ---------------------------------------------------------------------------


class GroupCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    routing_strategy: str = "least-busy"
    max_concurrency: int = 0
    priority: int = 10


class GroupUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    routing_strategy: Optional[str] = None
    max_concurrency: Optional[int] = None
    priority: Optional[int] = None


class GroupRecord(BaseModel):
    id: str
    name: str
    description: str = ""
    routing_strategy: str = "least-busy"
    max_concurrency: int = 0
    priority: int = 10
    created_at: str
    updated_at: str


class ModelMappingCreate(BaseModel):
    alias: str = Field(..., min_length=1, max_length=160)
    target_model: str = Field(..., min_length=1, max_length=160)
    node_id: Optional[str] = None
    match_type: str = "exact"  # "exact" | "prefix" | "wildcard"
    priority: int = 10
    enabled: bool = True
    notes: str = ""


class ModelMappingUpdate(BaseModel):
    alias: Optional[str] = None
    target_model: Optional[str] = None
    node_id: Optional[str] = None
    match_type: Optional[str] = None
    priority: Optional[int] = None
    enabled: Optional[bool] = None
    notes: Optional[str] = None


class ModelMappingRecord(BaseModel):
    id: str
    alias: str
    target_model: str
    node_id: Optional[str] = None
    match_type: str = "exact"
    priority: int = 10
    enabled: bool = True
    notes: str = ""
    created_at: str
    updated_at: str


class TaskCreate(BaseModel):
    task_type: str = Field(..., min_length=1, max_length=64)
    model: str = Field(..., min_length=1, max_length=160)
    payload: Dict[str, Any] = Field(default_factory=dict)
    batch_id: Optional[str] = None
    job_id: Optional[str] = None
    priority: int = 10
    max_retries: int = 2
    api_key_id: Optional[str] = None
    node_id: Optional[str] = None


class TaskRecord(BaseModel):
    id: str
    batch_id: Optional[str] = None
    job_id: Optional[str] = None
    task_type: str
    model: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: str = "queued"
    priority: int = 10
    retries: int = 0
    max_retries: int = 2
    api_key_id: Optional[str] = None
    node_id: Optional[str] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class TaskUpdate(BaseModel):
    status: Optional[str] = None
    priority: Optional[int] = None
    max_retries: Optional[int] = None
    node_id: Optional[str] = None
    error: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None


class BatchTaskItem(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Optional[str] = None
    task_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    size: Optional[str] = None
    steps: Optional[int] = None
    seed: Optional[int] = None
    n: Optional[int] = None
    negative_prompt: Optional[str] = None
    cfg_scale: Optional[float] = None
    mode: Optional[str] = None
    precision: Optional[str] = None
    speed: Optional[str] = None
    duration: Optional[float] = None
    priority: Optional[int] = None
    max_retries: Optional[int] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class BatchTaskCreate(BaseModel):
    task_type: str = "image"  # "image" | "video"
    model: str = "qwen-image-2.1-turbo"
    prompts: List[str] = Field(default_factory=list)
    items: List[BatchTaskItem] = Field(default_factory=list)
    batch_id: Optional[str] = None
    priority: int = 10
    max_retries: int = 2
    api_key_id: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class BatchStopNodesRequest(BaseModel):
    node_ids: List[str] = Field(default_factory=list)
    reason: str = "batch_stop"


class WebhookCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    provider: str = "generic"  # "feishu" | "slack" | "discord" | "generic"
    url: str = Field(..., min_length=8)
    secret: Optional[str] = None
    events: List[str] = Field(default_factory=list)
    enabled: bool = True


class WebhookUpdate(BaseModel):
    name: Optional[str] = None
    provider: Optional[str] = None
    url: Optional[str] = None
    secret: Optional[str] = None
    events: Optional[List[str]] = None
    enabled: Optional[bool] = None
    last_status: Optional[int] = None
    last_error: Optional[str] = None
    last_triggered_at: Optional[str] = None


class WebhookRecord(BaseModel):
    id: str
    name: str
    provider: str = "generic"
    url: str
    secret: Optional[str] = None
    events: List[str] = Field(default_factory=list)
    enabled: bool = True
    last_status: Optional[int] = None
    last_error: Optional[str] = None
    last_triggered_at: Optional[str] = None
    created_at: str
    updated_at: str


class HourlyMetricRecord(BaseModel):
    bucket: str
    model: str = "__all__"
    node_id: str = "__all__"
    total_requests: int = 0
    success_requests: int = 0
    error_requests: int = 0
    total_latency_ms: float = 0.0
    cu_burned_est: float = 0.0


class WebhookTestResponse(BaseModel):
    ok: bool = False
    webhook_id: str
    provider: str = "generic"
    event: str = "test"
    status_code: Optional[int] = None
    error: Optional[str] = None
    latency_ms: float = 0.0
    triggered_at: str


class AnalyticsSeriesPoint(BaseModel):
    bucket: str
    label: str
    total_requests: int = 0
    success_requests: int = 0
    error_requests: int = 0
    avg_latency_ms: float = 0.0
    cu_burned_est: float = 0.0


class AnalyticsModelBreakdown(BaseModel):
    model: str
    total_requests: int = 0
    success_requests: int = 0
    error_requests: int = 0
    success_rate: float = 100.0
    avg_latency_ms: float = 0.0
    share_pct: float = 0.0


class AnalyticsNodePerf(BaseModel):
    node_id: str
    node_name: str = ""
    status: str = "unknown"
    circuit_state: str = "closed"
    gpu_tier: str = ""
    vram_total_gb: float = 0.0
    vram_used_gb: float = 0.0
    queue_running: int = 0
    queue_pending: int = 0
    total_requests: int = 0
    success_requests: int = 0
    error_requests: int = 0
    success_rate: float = 100.0
    avg_latency_ms: float = 0.0
    cu_burned_est: float = 0.0


class AnalyticsResponse(BaseModel):
    range: str = "24h"
    hours: int = 24
    totals: Dict[str, Any] = Field(default_factory=dict)
    series: List[AnalyticsSeriesPoint] = Field(default_factory=list)
    models: List[AnalyticsModelBreakdown] = Field(default_factory=list)
    nodes: List[AnalyticsNodePerf] = Field(default_factory=list)
    pool: Dict[str, Any] = Field(default_factory=dict)


class CustomRecipeCreate(BaseModel):
    id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=120)
    short_description: str = ""
    description: str = ""
    backend_type: str = "comfyui"
    category: str = "general"
    recommended_gpu: str = "L4"
    supported_gpus: List[str] = Field(default_factory=list)
    min_vram_gb: int = 16
    disk_required_gb: int = 20
    estimated_deploy_minutes: int = 5
    estimated_cu_per_hr: float = 4.8
    default_port: int = 8188
    models: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    default_config: Dict[str, Any] = Field(default_factory=dict)
    setup_script: Optional[str] = None
    download_script: Optional[str] = None
    start_script: Optional[str] = None
    workflow_json: Optional[Union[str, Dict[str, Any]]] = None
    workflow_bindings: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class CustomRecipeUpdate(BaseModel):
    name: Optional[str] = None
    short_description: Optional[str] = None
    description: Optional[str] = None
    backend_type: Optional[str] = None
    category: Optional[str] = None
    recommended_gpu: Optional[str] = None
    supported_gpus: Optional[List[str]] = None
    min_vram_gb: Optional[int] = None
    disk_required_gb: Optional[int] = None
    estimated_deploy_minutes: Optional[int] = None
    estimated_cu_per_hr: Optional[float] = None
    default_port: Optional[int] = None
    models: Optional[List[str]] = None
    capabilities: Optional[List[str]] = None
    default_config: Optional[Dict[str, Any]] = None
    setup_script: Optional[str] = None
    download_script: Optional[str] = None
    start_script: Optional[str] = None
    workflow_json: Optional[Union[str, Dict[str, Any]]] = None
    workflow_bindings: Optional[Dict[str, Any]] = None
    enabled: Optional[bool] = None


class CustomRecipeRecord(BaseModel):
    id: str
    name: str
    short_description: str = ""
    description: str = ""
    backend_type: str = "comfyui"
    category: str = "general"
    recommended_gpu: str = "L4"
    supported_gpus: List[str] = Field(default_factory=list)
    min_vram_gb: int = 16
    disk_required_gb: int = 20
    estimated_deploy_minutes: int = 5
    estimated_cu_per_hr: float = 4.8
    default_port: int = 8188
    models: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    default_config: Dict[str, Any] = Field(default_factory=dict)
    setup_script: Optional[str] = None
    download_script: Optional[str] = None
    start_script: Optional[str] = None
    workflow_json: Optional[str] = None
    workflow_bindings: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    created_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# Settings Schemas
# ---------------------------------------------------------------------------


class GatewaySettings(BaseModel):
    default_auto_idle_minutes: int = 30
    require_api_key: bool = True
    health_check_interval_sec: int = 15
    default_public_base_url: str = "http://127.0.0.1:7860"
    proxy_url: Optional[str] = None
    allow_playground_bypass: bool = True
    routing_strategy: str = "least-busy"
    sticky_session_ttl_sec: int = 900
    circuit_failure_threshold: int = 2
    wake_on_demand_timeout_sec: int = 0
    vram_high_watermark_pct: float = 92.0
    hf_endpoint: str = ""


class SettingsUpdate(BaseModel):
    default_auto_idle_minutes: Optional[int] = None
    require_api_key: Optional[bool] = None
    health_check_interval_sec: Optional[int] = None
    default_public_base_url: Optional[str] = None
    proxy_url: Optional[str] = None
    allow_playground_bypass: Optional[bool] = None
    routing_strategy: Optional[str] = None
    sticky_session_ttl_sec: Optional[int] = None
    circuit_failure_threshold: Optional[int] = None
    wake_on_demand_timeout_sec: Optional[int] = None
    vram_high_watermark_pct: Optional[float] = None
    hf_endpoint: Optional[str] = None


# ---------------------------------------------------------------------------
# Model Hub & VRAM Guardrail Schemas (v3.1)
# ---------------------------------------------------------------------------


class HubInspectRequest(BaseModel):
    query_or_url: Optional[str] = None
    url: Optional[str] = None
    repo_id: Optional[str] = None
    source: Optional[str] = None
    precision: str = "auto"
    quantization: Optional[str] = None
    offload_mode: str = "auto"
    context_length: int = 8192
    max_resolution: Optional[int] = None
    max_frames: int = 49
    selected_gpu: Optional[str] = None
    gpu_tier: Optional[str] = None
    token: Optional[str] = None
    variant_id: Optional[str] = None
    base_model_repo: Optional[str] = None


class HubEstimateRequest(BaseModel):
    modality: str = "text"
    source: str = "huggingface"
    repo_id: str = ""
    name: str = ""
    runtime_id: Optional[str] = None
    architecture: Optional[str] = None
    weight_bytes: Optional[int] = None
    param_billions: Optional[float] = None
    precision: str = "auto"
    quantization: Optional[str] = None
    offload_mode: str = "auto"
    context_length: int = 8192
    max_resolution: Optional[int] = None
    max_frames: int = 49
    selected_gpu: Optional[str] = None
    gpu_tier: Optional[str] = None
    gated: bool = False
    requires_token: bool = False
    has_token: bool = False
    is_lora: bool = False
    base_model: Optional[str] = None
    base_model_repo: Optional[str] = None
    lora_scale: float = 0.85
    variant_id: Optional[str] = None


class HubDeployRequest(BaseModel):
    source: Optional[str] = None
    repo_id: str = ""
    query_or_url: Optional[str] = None
    url: Optional[str] = None
    name: Optional[str] = None
    modality: Optional[str] = None
    runtime_id: Optional[str] = None
    account_id: Optional[str] = None
    gpu_tier: Optional[str] = None
    high_mem: bool = False
    precision: str = "auto"
    quantization: Optional[str] = None
    offload_mode: str = "auto"
    context_length: int = 8192
    max_resolution: Optional[int] = None
    max_frames: int = 49
    weight_bytes: Optional[int] = None
    param_billions: Optional[float] = None
    architecture: Optional[str] = None
    base_model: Optional[str] = None
    is_gguf: Optional[bool] = None
    is_single_file: Optional[bool] = None
    gguf_filename: Optional[str] = None
    variant_id: Optional[str] = None
    is_lora: Optional[bool] = None
    base_model_repo: Optional[str] = None
    lora_scale: float = 0.85
    gated: bool = False
    requires_token: bool = False
    allow_vram_overflow: bool = False
    auto_deploy: bool = True
    drive_cache_enabled: bool = False
    auto_idle_minutes: int = 30
    priority: int = 10
    weight: int = 100
    max_concurrency: int = 1
    group_id: str = "default"
    tags: List[str] = Field(default_factory=list)
    tunnel_mode: str = "cloudflared_quick"
    wake_on_demand: bool = False
    token: Optional[str] = None
    fallback_gpus: List[str] = Field(default_factory=list)
    auto_fallback_gpus: bool = True
    queue_wait_minutes: int = Field(default=0, ge=0, le=120)
    lora_url: Optional[str] = None
    lora_repo: Optional[str] = None
    file_url: Optional[str] = None
    served_model_name: Optional[str] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)


class HubBookmarkCreate(BaseModel):
    id: Optional[str] = None
    source: str = "huggingface"
    repo_id: str = Field(..., min_length=1)
    name: Optional[str] = None
    modality: str = "text"
    runtime_id: Optional[str] = None
    variant_id: Optional[str] = None
    preferred_gpu: Optional[str] = None
    precision: str = "auto"
    offload_mode: str = "auto"
    base_model_repo: Optional[str] = None
    lora_scale: float = 0.85
    config: Dict[str, Any] = Field(default_factory=dict)
    is_starred: Optional[bool] = None


class HubBookmarkRecord(BaseModel):
    id: str
    source: str = "huggingface"
    repo_id: str
    name: str = ""
    modality: str = "text"
    runtime_id: Optional[str] = None
    variant_id: Optional[str] = None
    preferred_gpu: Optional[str] = None
    precision: str = "auto"
    offload_mode: str = "auto"
    base_model_repo: Optional[str] = None
    lora_scale: float = 0.85
    config: Dict[str, Any] = Field(default_factory=dict)
    is_starred: bool = False
    deploy_count: int = 0
    last_deployed_at: Optional[str] = None
    created_at: str
    updated_at: str
