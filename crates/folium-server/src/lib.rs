use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query, State,
    },
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
    Json, Router,
};
use folium_app::{AppError, ExecuteOrderRequest, FoliumApp, OrderPreviewRequest};
use folium_backtest::BacktestConfig;
use folium_domain::DomainEvent;
use rand::RngCore;
use rust_embed::Embed;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::broadcast;
use tower_http::cors::{AllowOrigin, CorsLayer};

#[derive(Embed)]
#[folder = "../../web/dist"]
struct WebAssets;

#[derive(Clone)]
pub struct ServerState {
    pub app: Arc<FoliumApp>,
    pub tx: broadcast::Sender<DomainEvent>,
    pub token: String,
    pub token_path: PathBuf,
}

fn generate_ephemeral_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}

fn write_token_file(path: &std::path::Path, token: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, token)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn is_authorized(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth.strip_prefix("Bearer ") {
            if tok.trim() == expected {
                return true;
            }
        }
    }
    if let Some(cookie) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) {
        for part in cookie.split(';') {
            let trimmed = part.trim();
            if let Some(val) = trimmed.strip_prefix("folium_session=") {
                if val == expected {
                    return true;
                }
            }
        }
    }
    false
}

fn app_err_response(err: AppError) -> Response {
    let (status, msg) = match err {
        AppError::Forbidden(m) => (StatusCode::FORBIDDEN, m),
        AppError::NotFound(m) => (StatusCode::NOT_FOUND, m),
        AppError::Rejected(m) => (StatusCode::BAD_REQUEST, m),
        AppError::Domain(e) => (StatusCode::BAD_REQUEST, e.to_string()),
        AppError::Storage(folium_storage::StorageError::Conflict(m)) => (StatusCode::CONFLICT, m),
        other => (StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
    };
    (status, Json(json!({ "error": msg }))).into_response()
}

pub fn build_router(state: ServerState, port: u16) -> Router {
    let allowed = [
        format!("http://127.0.0.1:{port}"),
        format!("http://localhost:{port}"),
        "http://127.0.0.1:5173".to_string(),
        "http://localhost:5173".to_string(),
    ];
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(
            allowed.iter().filter_map(|s| HeaderValue::from_str(s).ok()),
        ))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE])
        .allow_credentials(true);

    Router::new()
        .route("/health", get(health_handler))
        .route("/auth/bootstrap", get(auth_bootstrap))
        .route("/ws/events", get(ws_handler))
        .route("/api/v1/data/tickers", get(data_tickers))
        .route("/api/v1/data/inspect/{symbol}", get(data_inspect))
        .route("/api/v1/scanner/signals", get(scanner_signals))
        .route("/api/v1/portfolio/summary", get(portfolio_summary))
        .route("/api/v1/portfolio/fills", get(portfolio_fills))
        .route("/api/v1/orders/preview", post(orders_preview))
        .route("/api/v1/orders", post(orders_execute))
        .route("/api/v1/backtest", post(backtest_run))
        .route("/api/v1/models", get(models_list))
        .route("/api/v1/models/{id}/promote", post(models_promote))
        .route("/api/v1/snapshot/meta", get(snapshot_meta))
        .route("/api/v1/snapshot/ksei/{symbol}", get(snapshot_ksei))
        .route("/api/v1/snapshot/screener", get(snapshot_screener))
        .route("/api/v1/snapshot/macro", get(snapshot_macro))
        .fallback(static_handler)
        .layer(cors)
        .with_state(state)
}

async fn health_handler(State(st): State<ServerState>) -> impl IntoResponse {
    Json(st.app.health())
}

#[derive(Deserialize)]
struct AuthQuery {
    token: String,
}

async fn auth_bootstrap(State(st): State<ServerState>, Query(q): Query<AuthQuery>) -> Response {
    if q.token != st.token {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "invalid token" }))).into_response();
    }
    let cookie = format!(
        "folium_session={}; HttpOnly; SameSite=Strict; Path=/",
        st.token
    );
    let mut resp = Redirect::to("/").into_response();
    if let Ok(hv) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, hv);
    }
    resp
}

async fn ws_handler(
    State(st): State<ServerState>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    }
    let rx = st.tx.subscribe();
    ws.on_upgrade(move |socket| handle_ws(socket, rx))
}

async fn handle_ws(mut socket: WebSocket, mut rx: broadcast::Receiver<DomainEvent>) {
    loop {
        tokio::select! {
            evt = rx.recv() => {
                match evt {
                    Ok(ev) => {
                        if let Ok(txt) = serde_json::to_string(&ev) {
                            if socket.send(Message::Text(txt.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Ping(b))) => {
                        let _ = socket.send(Message::Pong(b)).await;
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

async fn data_tickers(State(st): State<ServerState>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.market.get_available_tickers() {
        Ok(list) => Json(json!({ "tickers": list })).into_response(),
        Err(e) => app_err_response(AppError::Storage(e)),
    }
}

#[derive(Deserialize)]
struct LimitQuery {
    limit: Option<usize>,
}

async fn data_inspect(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Path(symbol): Path<String>,
    Query(q): Query<LimitQuery>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.inspect_ticker(&symbol, q.limit.unwrap_or(180)) {
        Ok(data) => Json(data).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn scanner_signals(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Query(q): Query<LimitQuery>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.scan_signals(q.limit.unwrap_or(45)) {
        Ok(signals) => Json(json!({ "signals": signals })).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn portfolio_summary(State(st): State<ServerState>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.portfolio_summary() {
        Ok(sum) => Json(sum).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn portfolio_fills(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Query(q): Query<LimitQuery>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.state.list_fills("paper_default", q.limit.unwrap_or(50)) {
        Ok(fills) => Json(json!({ "fills": fills })).into_response(),
        Err(e) => app_err_response(AppError::Storage(e)),
    }
}

async fn orders_preview(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Json(req): Json<OrderPreviewRequest>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.preview_order(&req) {
        Ok(res) => Json(res).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn orders_execute(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Json(req): Json<ExecuteOrderRequest>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.execute_order(&req) {
        Ok(fill) => {
            let _ = st.tx.send(DomainEvent::OrderFilled {
                fill_id: fill.fill_id.clone(),
                order_id: fill.order_id.clone(),
                ticker: fill.ticker.clone(),
                side: fill.side,
                quantity_shares: fill.quantity_shares,
                execution_price_idr: (fill.execution_price_sen as f64) / 100.0,
            });
            if let Ok(sum) = st.app.portfolio_summary() {
                let _ = st.tx.send(DomainEvent::PortfolioUpdated {
                    account_id: sum.account_id,
                    nav_idr: sum.nav_idr,
                    cash_idr: sum.cash_idr,
                });
            }
            (StatusCode::CREATED, Json(fill)).into_response()
        }
        Err(e) => app_err_response(e),
    }
}

async fn backtest_run(
    State(st): State<ServerState>,
    headers: HeaderMap,
    body: Option<Json<BacktestConfig>>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let cfg = body.map(|b| b.0).unwrap_or_default();
    match st.app.run_backtest(&cfg) {
        Ok(rep) => Json(rep).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn models_list(State(st): State<ServerState>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.list_models() {
        Ok(models) => Json(json!({ "models": models })).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn models_promote(
    State(st): State<ServerState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !is_authorized(&headers, &st.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match st.app.promote_model(&id, "api", "Promoted via folium-server") {
        Ok(m) => Json(m).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn snapshot_meta(State(st): State<ServerState>) -> Response {
    match st.app.snapshot_meta() {
        Ok(m) => Json(m).into_response(),
        Err(e) => app_err_response(e),
    }
}

#[derive(Deserialize)]
struct MonthsQuery {
    months: Option<usize>,
}

async fn snapshot_ksei(
    State(st): State<ServerState>,
    Path(symbol): Path<String>,
    Query(q): Query<MonthsQuery>,
) -> Response {
    match st.app.snapshot_ksei(&symbol, q.months.unwrap_or(12)) {
        Ok(rows) => Json(json!({ "symbol": symbol, "rows": rows })).into_response(),
        Err(e) => app_err_response(e),
    }
}

#[derive(Deserialize)]
struct ScreenerQuery {
    in_idx500: Option<bool>,
    min_adv20: Option<f64>,
    limit: Option<usize>,
}

async fn snapshot_screener(
    State(st): State<ServerState>,
    Query(q): Query<ScreenerQuery>,
) -> Response {
    let meta = match st.app.snapshot_meta() {
        Ok(m) => m,
        Err(e) => return app_err_response(e),
    };
    match st.app.snapshot_screener(
        q.in_idx500.unwrap_or(true),
        q.min_adv20.unwrap_or(0.0),
        q.limit.unwrap_or(100),
    ) {
        Ok(rows) => Json(json!({
            "available": meta.available,
            "data_as_of": meta.data_as_of,
            "active_research_model_id": meta.active_research_model_id,
            "rows": rows
        }))
        .into_response(),
        Err(e) => app_err_response(e),
    }
}

#[derive(Deserialize)]
struct DaysQuery {
    days: Option<usize>,
}

async fn snapshot_macro(State(st): State<ServerState>, Query(q): Query<DaysQuery>) -> Response {
    match st.app.snapshot_macro(q.days.unwrap_or(60)) {
        Ok(rows) => Json(json!({ "rows": rows })).into_response(),
        Err(e) => app_err_response(e),
    }
}

async fn static_handler(uri: axum::http::Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let req_path = if path.is_empty() { "index.html" } else { path };
    if let Some(content) = WebAssets::get(req_path) {
        let mime = mime_guess::from_path(req_path).first_or_octet_stream();
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, mime.as_ref().to_string())],
            content.data.into_owned(),
        )
            .into_response();
    }
    if let Some(index) = WebAssets::get("index.html") {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8".to_string())],
            index.data.into_owned(),
        )
            .into_response();
    }
    (StatusCode::NOT_FOUND, "embedded web GUI not built yet").into_response()
}

pub async fn run_server(app: Arc<FoliumApp>, port: u16) -> anyhow::Result<String> {
    let token = generate_ephemeral_token();
    let token_path = app.config.token_path.clone();
    write_token_file(&token_path, &token)?;

    let (tx, _) = broadcast::channel(256);
    let state = ServerState {
        app,
        tx,
        token: token.clone(),
        token_path: token_path.clone(),
    };
    let router = build_router(state, port);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("folium-server listening on http://{addr}");

    let tok_for_cleanup = token_path.clone();
    let shutdown = async move {
        let _ = tokio::signal::ctrl_c().await;
        let _ = std::fs::remove_file(&tok_for_cleanup);
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use folium_domain::{FoliumConfig, ModelTrack, ModelVersion};
    use tempfile::tempdir;
    use tower::ServiceExt;

    #[tokio::test]
    async fn research_track_promote_and_order_return_403() {
        let dir = tempdir().unwrap();
        let cfg = FoliumConfig::load_from_home(dir.path());
        let app = Arc::new(FoliumApp::new(cfg).unwrap());
        let rm = ModelVersion {
            version_id: "res_idx_v1".into(),
            model_type: "xgboost".into(),
            version_num: 1,
            track: ModelTrack::Research,
            stage: "staging".into(),
            runtime_format: "onnx".into(),
            opset_version: 17,
            bundle_dir: "models/res_idx_v1".into(),
            manifest_sha256: "a".repeat(64),
            artifact_sha256: "b".repeat(64),
            feature_schema_hash: "c".repeat(64),
            created_at: "2026-12-28T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: "research model".into(),
        };
        app.state.insert_model_for_test(&rm).unwrap();

        let (tx, _) = broadcast::channel(8);
        let state = ServerState {
            app,
            tx,
            token: "test-tok".into(),
            token_path: dir.path().join("daemon.token"),
        };
        let router = build_router(state, 8000);

        let r1 = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/res_idx_v1/promote")
                    .header("authorization", "Bearer test-tok")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::FORBIDDEN);

        let r2 = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/orders")
                    .header("authorization", "Bearer test-tok")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"ticker":"BBCA.JK","side":"BUY","lots":1,"price_idr":9000,"preview_token":"t","idempotency_key":"k","model_version_id":"res_idx_v1"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::FORBIDDEN);
    }
}
