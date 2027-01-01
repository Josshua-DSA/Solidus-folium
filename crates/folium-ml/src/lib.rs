use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use folium_domain::{ModelTrack, ModelVersion};
use folium_features::{v2, FeatureContract, FEATURE_COUNT};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MlError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("research track model '{0}' cannot be loaded for live inference")]
    ResearchTrackBlocked(String),
    #[error("model '{0}' is stage '{1}', expected 'production'")]
    NotProduction(String, String),
    #[error("sha256 mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("feature_schema_hash mismatch: expected {expected}, got {actual}")]
    SchemaHashMismatch { expected: String, actual: String },
    #[error("golden vector check failed: max_abs_diff={diff:.6e} > {tol:.6e} or argmax mismatch")]
    GoldenMismatch { diff: f32, tol: f32 },
    #[error("onnx runtime unavailable: {0}")]
    RuntimeUnavailable(String),
    #[error("inference error: {0}")]
    Inference(String),
}

pub type MlResult<T> = Result<T, MlError>;

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub version_id: String,
    pub model_type: String,
    pub track: String,
    pub runtime: ManifestRuntime,
    pub artifacts: ManifestArtifacts,
    pub feature_contract: ManifestFeatureContract,
    pub golden_verification: ManifestGolden,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestRuntime {
    #[serde(default)]
    pub input_name: String,
    #[serde(default)]
    pub seq_input_name: Option<String>,
    #[serde(default)]
    pub tab_input_name: Option<String>,
    pub opset_version: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestArtifacts {
    pub model: ArtifactEntry,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArtifactEntry {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestFeatureContract {
    pub feature_schema_hash: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestGolden {
    pub path: String,
    pub sha256: String,
    pub max_abs_tol: f32,
    pub argmax_must_match: bool,
}

#[derive(Debug, Deserialize)]
struct GoldenFile {
    feature_schema_hash: String,
    vectors: Vec<GoldenVector>,
}

#[derive(Debug, Deserialize)]
struct GoldenVector {
    #[serde(default)]
    input: Vec<f32>,
    #[serde(default)]
    seq_in: Vec<Vec<f32>>,
    #[serde(default)]
    tab_in: Vec<f32>,
    expected_probabilities: Vec<f32>,
    expected_label: i64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V2Prediction {
    pub probabilities: [f32; 3],
    pub meta_confidence: Option<f32>,
    pub uncertainty: Option<f32>,
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

pub fn find_onnxruntime_dylib(artifacts_dir: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(root) = artifacts_dir.parent() {
        let capi_dir = root.join("ml_lab/.venv/lib");
        if capi_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&capi_dir) {
                for entry in entries.flatten() {
                    let sp = entry.path().join("site-packages/onnxruntime/capi");
                    if sp.is_dir() {
                        if let Ok(libs) = std::fs::read_dir(&sp) {
                            for lib in libs.flatten() {
                                let name = lib.file_name().to_string_lossy().to_string();
                                if name.starts_with("libonnxruntime.so") && lib.path().is_file() {
                                    return Some(lib.path());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for cand in ["/usr/lib/libonnxruntime.so", "/usr/local/lib/libonnxruntime.so"] {
        let pb = PathBuf::from(cand);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn ensure_ort_initialized(artifacts_dir: &Path) -> MlResult<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        let dylib = find_onnxruntime_dylib(artifacts_dir)
            .ok_or_else(|| "set ORT_DYLIB_PATH or sync ml_lab/.venv with onnxruntime".to_string())?;
        let env = ort::init_from(dylib.to_string_lossy().as_ref())
            .map_err(|e| e.to_string())?
            .build()
            .map_err(|e| e.to_string())?;
        Ok(env)
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(MlError::RuntimeUnavailable(msg.clone())),
    }
}

pub fn sha256_file(path: &Path) -> MlResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub struct ProductionModel {
    pub version_id: String,
    pub model_type: String,
    pub opset_version: i64,
    contract: FeatureContract,
    input_name: String,
    seq_input_name: String,
    tab_input_name: String,
    session: Mutex<Session>,
}

impl ProductionModel {
    pub fn contract(&self) -> FeatureContract {
        self.contract
    }

    /// Fail-closed load gate enforcing track==production, stage==production,
    /// SHA-256 checksums, canonical feature_schema_hash, and golden vector parity.
    pub fn load_verified(
        model: &ModelVersion,
        artifacts_dir: &Path,
        allow_staging: bool,
    ) -> MlResult<Self> {
        if model.track != ModelTrack::Production {
            return Err(MlError::ResearchTrackBlocked(model.version_id.clone()));
        }
        if !allow_staging && model.stage != "production" {
            return Err(MlError::NotProduction(
                model.version_id.clone(),
                model.stage.clone(),
            ));
        }

        let bundle_dir = artifacts_dir.join(&model.bundle_dir);
        let manifest_path = bundle_dir.join("manifest.json");
        let actual_manifest_sha = sha256_file(&manifest_path)?;
        if actual_manifest_sha != model.manifest_sha256 {
            return Err(MlError::ChecksumMismatch {
                file: "manifest.json".to_string(),
                expected: model.manifest_sha256.clone(),
                actual: actual_manifest_sha,
            });
        }

        let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
        if manifest.track != "production" {
            return Err(MlError::ResearchTrackBlocked(manifest.version_id));
        }
        let contract =
            FeatureContract::from_schema_hash(&manifest.feature_contract.feature_schema_hash)
                .ok_or_else(|| MlError::SchemaHashMismatch {
                    expected: format!(
                        "{} | {}",
                        FeatureContract::V1Flat29.schema_hash(),
                        FeatureContract::V2Foundation.schema_hash()
                    ),
                    actual: manifest.feature_contract.feature_schema_hash.clone(),
                })?;

        let onnx_path = bundle_dir.join(&manifest.artifacts.model.path);
        let actual_onnx_sha = sha256_file(&onnx_path)?;
        if actual_onnx_sha != manifest.artifacts.model.sha256 {
            return Err(MlError::ChecksumMismatch {
                file: manifest.artifacts.model.path.clone(),
                expected: manifest.artifacts.model.sha256.clone(),
                actual: actual_onnx_sha,
            });
        }

        let golden_path = bundle_dir.join(&manifest.golden_verification.path);
        let actual_golden_sha = sha256_file(&golden_path)?;
        if actual_golden_sha != manifest.golden_verification.sha256 {
            return Err(MlError::ChecksumMismatch {
                file: manifest.golden_verification.path.clone(),
                expected: manifest.golden_verification.sha256.clone(),
                actual: actual_golden_sha,
            });
        }

        let golden: GoldenFile = serde_json::from_str(&std::fs::read_to_string(&golden_path)?)?;
        if golden.feature_schema_hash != manifest.feature_contract.feature_schema_hash {
            return Err(MlError::SchemaHashMismatch {
                expected: manifest.feature_contract.feature_schema_hash.clone(),
                actual: golden.feature_schema_hash,
            });
        }
        if golden.vectors.is_empty() {
            return Err(MlError::Inference(
                "golden_vectors.json must contain at least 1 vector".to_string(),
            ));
        }

        let seq_input_name = manifest
            .runtime
            .seq_input_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "seq_in".to_string());
        let tab_input_name = manifest
            .runtime
            .tab_input_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "tab_in".to_string());

        let env = ensure_ort_initialized(artifacts_dir)?;
        let mut session = Session::builder(env)
            .map_err(|e| MlError::Inference(e.to_string()))?
            .commit_from_file(&onnx_path)
            .map_err(|e| MlError::Inference(e.to_string()))?;

        // Run startup golden vector verification
        let mut max_diff = 0.0_f32;
        match contract {
            FeatureContract::V1Flat29 => {
                for vec_item in &golden.vectors {
                    if vec_item.expected_probabilities.len() != 3
                        || vec_item.input.len() != FEATURE_COUNT
                    {
                        return Err(MlError::Inference("invalid golden vector shape".to_string()));
                    }
                    let out = run_session_batch(
                        &mut session,
                        &manifest.runtime.input_name,
                        &vec_item.input,
                        1,
                    )?;
                    let probs = [out[0], out[1], out[2]];
                    let mut best_idx = 0usize;
                    for c in 0..3 {
                        if !probs[c].is_finite() {
                            return Err(MlError::Inference("non-finite golden output".to_string()));
                        }
                        let d = (probs[c] - vec_item.expected_probabilities[c]).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                        if probs[c] > probs[best_idx] {
                            best_idx = c;
                        }
                    }
                    if max_diff > manifest.golden_verification.max_abs_tol {
                        return Err(MlError::GoldenMismatch {
                            diff: max_diff,
                            tol: manifest.golden_verification.max_abs_tol,
                        });
                    }
                    if manifest.golden_verification.argmax_must_match
                        && (best_idx as i64) != vec_item.expected_label
                    {
                        return Err(MlError::GoldenMismatch {
                            diff: max_diff,
                            tol: manifest.golden_verification.max_abs_tol,
                        });
                    }
                }
            }
            FeatureContract::V2Foundation => {
                let n_vecs = golden.vectors.len();
                let mut seqs_flat =
                    Vec::with_capacity(n_vecs * v2::SEQ_LEN * v2::SEQ_CHANNELS);
                let mut tabs_flat = Vec::with_capacity(n_vecs * v2::TAB_DIM);
                for vec_item in &golden.vectors {
                    if vec_item.expected_probabilities.len() != 3
                        || vec_item.seq_in.len() != v2::SEQ_LEN
                        || vec_item.seq_in.iter().any(|r| r.len() != v2::SEQ_CHANNELS)
                        || vec_item.tab_in.len() != v2::TAB_DIM
                    {
                        return Err(MlError::Inference(
                            "invalid v2 golden vector shape".to_string(),
                        ));
                    }
                    for row in &vec_item.seq_in {
                        for &val in row {
                            if !val.is_finite() {
                                return Err(MlError::Inference(
                                    "non-finite value in v2 golden seq_in".to_string(),
                                ));
                            }
                            seqs_flat.push(val);
                        }
                    }
                    if vec_item.tab_in.iter().any(|v| !v.is_finite()) {
                        return Err(MlError::Inference(
                            "non-finite value in v2 golden tab_in".to_string(),
                        ));
                    }
                    tabs_flat.extend_from_slice(&vec_item.tab_in);
                }
                let preds = run_session_v2_batch(
                    &mut session,
                    &seq_input_name,
                    &tab_input_name,
                    &seqs_flat,
                    &tabs_flat,
                    n_vecs,
                )?;
                for (vec_item, pred) in golden.vectors.iter().zip(preds.iter()) {
                    let probs = pred.probabilities;
                    let mut best_idx = 0usize;
                    for c in 0..3 {
                        if !probs[c].is_finite() {
                            return Err(MlError::Inference("non-finite golden output".to_string()));
                        }
                        let d = (probs[c] - vec_item.expected_probabilities[c]).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                        if probs[c] > probs[best_idx] {
                            best_idx = c;
                        }
                    }
                    if max_diff > manifest.golden_verification.max_abs_tol {
                        return Err(MlError::GoldenMismatch {
                            diff: max_diff,
                            tol: manifest.golden_verification.max_abs_tol,
                        });
                    }
                    if manifest.golden_verification.argmax_must_match
                        && (best_idx as i64) != vec_item.expected_label
                    {
                        return Err(MlError::GoldenMismatch {
                            diff: max_diff,
                            tol: manifest.golden_verification.max_abs_tol,
                        });
                    }
                }
            }
        }

        Ok(Self {
            version_id: manifest.version_id,
            model_type: manifest.model_type,
            opset_version: manifest.runtime.opset_version,
            contract,
            input_name: manifest.runtime.input_name,
            seq_input_name,
            tab_input_name,
            session: Mutex::new(session),
        })
    }

    pub fn predict_single(&self, features: &[f64; FEATURE_COUNT]) -> MlResult<[f32; 3]> {
        if self.contract != FeatureContract::V1Flat29 {
            return Err(MlError::Inference(
                "predict_single requires a v1 flat-29 model".to_string(),
            ));
        }
        let mut buf = [0.0_f32; FEATURE_COUNT];
        for i in 0..FEATURE_COUNT {
            if !features[i].is_finite() {
                return Err(MlError::Inference(format!(
                    "non-finite feature at index {i}: {}",
                    features[i]
                )));
            }
            buf[i] = features[i] as f32;
        }
        let mut sess = self
            .session
            .lock()
            .map_err(|_| MlError::Inference("session mutex poisoned".to_string()))?;
        let out = run_session_batch(&mut sess, &self.input_name, &buf, 1)?;
        Ok([out[0], out[1], out[2]])
    }

    pub fn predict_v2(&self, seq_flat: &[f32], tab: &[f32]) -> MlResult<V2Prediction> {
        if self.contract != FeatureContract::V2Foundation {
            return Err(MlError::Inference(
                "predict_v2 requires a v2 dual-input model".to_string(),
            ));
        }
        let expected_seq = v2::SEQ_LEN * v2::SEQ_CHANNELS;
        if seq_flat.len() != expected_seq || tab.len() != v2::TAB_DIM {
            return Err(MlError::Inference(format!(
                "invalid v2 tensor shape: seq={} (expected {expected_seq}), tab={} (expected {})",
                seq_flat.len(),
                tab.len(),
                v2::TAB_DIM
            )));
        }
        if seq_flat.iter().any(|v| !v.is_finite()) || tab.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Inference(
                "non-finite input in predict_v2".to_string(),
            ));
        }
        let mut sess = self
            .session
            .lock()
            .map_err(|_| MlError::Inference("session mutex poisoned".to_string()))?;
        run_session_v2_single(&mut sess, &self.seq_input_name, &self.tab_input_name, seq_flat, tab)
    }

    pub fn predict_v2_batch(
        &self,
        seqs_flat: &[f32],
        tabs_flat: &[f32],
        batch_size: usize,
    ) -> MlResult<Vec<V2Prediction>> {
        if self.contract != FeatureContract::V2Foundation {
            return Err(MlError::Inference(
                "predict_v2_batch requires a v2 dual-input model".to_string(),
            ));
        }
        let seq_stride = v2::SEQ_LEN * v2::SEQ_CHANNELS;
        let expected_seq = batch_size
            .checked_mul(seq_stride)
            .ok_or_else(|| MlError::Inference("v2 batch seq size overflow".to_string()))?;
        let expected_tab = batch_size
            .checked_mul(v2::TAB_DIM)
            .ok_or_else(|| MlError::Inference("v2 batch tab size overflow".to_string()))?;
        if seqs_flat.len() != expected_seq || tabs_flat.len() != expected_tab {
            return Err(MlError::Inference(format!(
                "invalid v2 batch shape: seq={} (expected {expected_seq}), tab={} (expected {expected_tab})",
                seqs_flat.len(),
                tabs_flat.len()
            )));
        }
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        if seqs_flat.iter().any(|v| !v.is_finite()) || tabs_flat.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Inference(
                "non-finite input in predict_v2_batch".to_string(),
            ));
        }
        let mut sess = self
            .session
            .lock()
            .map_err(|_| MlError::Inference("session mutex poisoned".to_string()))?;
        run_session_v2_batch(
            &mut sess,
            &self.seq_input_name,
            &self.tab_input_name,
            seqs_flat,
            tabs_flat,
            batch_size,
        )
    }
}

const V2_ORT_MAX_BATCH: usize = 32;

#[allow(dead_code)]
fn run_session_v2_single(
    session: &mut Session,
    seq_name: &str,
    tab_name: &str,
    seq_flat: &[f32],
    tab: &[f32],
) -> MlResult<V2Prediction> {
    let seq_tensor = Tensor::<f32>::from_array((
        vec![1usize, v2::SEQ_LEN, v2::SEQ_CHANNELS],
        seq_flat.to_vec(),
    ))
    .map_err(|e| MlError::Inference(e.to_string()))?;
    let tab_tensor = Tensor::<f32>::from_array((vec![1usize, v2::TAB_DIM], tab.to_vec()))
        .map_err(|e| MlError::Inference(e.to_string()))?;
    let inputs = ort::inputs![seq_name => seq_tensor, tab_name => tab_tensor];
    let outputs = session
        .run(inputs)
        .map_err(|e| MlError::Inference(e.to_string()))?;
    if outputs.len() < 2 {
        return Err(MlError::Inference(
            "expected [label, probabilities] ONNX outputs".to_string(),
        ));
    }
    let probabilities = {
        let (_shape, probs) = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Inference(e.to_string()))?;
        if probs.len() != 3 || probs.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Inference(
                "invalid v2 probabilities output".to_string(),
            ));
        }
        [probs[0], probs[1], probs[2]]
    };
    let meta_confidence = if outputs.len() >= 3 {
        let (_shape, s) = outputs[2]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Inference(e.to_string()))?;
        let val = s
            .first()
            .copied()
            .ok_or_else(|| MlError::Inference("non-finite v2 meta_confidence/uncertainty".to_string()))?;
        if !val.is_finite() {
            return Err(MlError::Inference(
                "non-finite v2 meta_confidence/uncertainty".to_string(),
            ));
        }
        Some(val)
    } else {
        None
    };
    let uncertainty = if outputs.len() >= 4 {
        let (_shape, s) = outputs[3]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Inference(e.to_string()))?;
        let val = s
            .first()
            .copied()
            .ok_or_else(|| MlError::Inference("non-finite v2 meta_confidence/uncertainty".to_string()))?;
        if !val.is_finite() {
            return Err(MlError::Inference(
                "non-finite v2 meta_confidence/uncertainty".to_string(),
            ));
        }
        Some(val)
    } else {
        None
    };
    Ok(V2Prediction {
        probabilities,
        meta_confidence,
        uncertainty,
    })
}

fn run_session_v2_batch(
    session: &mut Session,
    seq_name: &str,
    tab_name: &str,
    seqs_flat: &[f32],
    tabs_flat: &[f32],
    batch_size: usize,
) -> MlResult<Vec<V2Prediction>> {
    let seq_stride = v2::SEQ_LEN * v2::SEQ_CHANNELS;
    let expected_seq = batch_size
        .checked_mul(seq_stride)
        .ok_or_else(|| MlError::Inference("v2 batch seq size overflow".to_string()))?;
    let expected_tab = batch_size
        .checked_mul(v2::TAB_DIM)
        .ok_or_else(|| MlError::Inference("v2 batch tab size overflow".to_string()))?;
    if seqs_flat.len() != expected_seq || tabs_flat.len() != expected_tab {
        return Err(MlError::Inference(format!(
            "invalid v2 batch shape: seq={} (expected {expected_seq}), tab={} (expected {expected_tab})",
            seqs_flat.len(),
            tabs_flat.len()
        )));
    }
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    if seqs_flat.iter().any(|v| !v.is_finite()) || tabs_flat.iter().any(|v| !v.is_finite()) {
        return Err(MlError::Inference(
            "non-finite input in run_session_v2_batch".to_string(),
        ));
    }

    let mut results = Vec::with_capacity(batch_size);
    let mut offset = 0usize;
    while offset < batch_size {
        let chunk = (batch_size - offset).min(V2_ORT_MAX_BATCH);
        let seq_slice = &seqs_flat[(offset * seq_stride)..((offset + chunk) * seq_stride)];
        let tab_slice = &tabs_flat[(offset * v2::TAB_DIM)..((offset + chunk) * v2::TAB_DIM)];
        let seq_tensor = Tensor::<f32>::from_array((
            vec![chunk, v2::SEQ_LEN, v2::SEQ_CHANNELS],
            seq_slice.to_vec(),
        ))
        .map_err(|e| MlError::Inference(e.to_string()))?;
        let tab_tensor = Tensor::<f32>::from_array((vec![chunk, v2::TAB_DIM], tab_slice.to_vec()))
            .map_err(|e| MlError::Inference(e.to_string()))?;
        let inputs = ort::inputs![seq_name => seq_tensor, tab_name => tab_tensor];
        let outputs = session
            .run(inputs)
            .map_err(|e| MlError::Inference(e.to_string()))?;
        if outputs.len() < 2 {
            return Err(MlError::Inference(
                "expected [label, probabilities] ONNX outputs".to_string(),
            ));
        }
        let probs_vec = {
            let (_shape, probs) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Inference(e.to_string()))?;
            if probs.len() != chunk * 3 || probs.iter().any(|v| !v.is_finite()) {
                return Err(MlError::Inference(
                    "invalid v2 probabilities output".to_string(),
                ));
            }
            probs.to_vec()
        };
        let metas_vec = if outputs.len() >= 3 {
            let (_shape, s) = outputs[2]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Inference(e.to_string()))?;
            if s.len() != chunk || s.iter().any(|v| !v.is_finite()) {
                return Err(MlError::Inference(
                    "non-finite v2 meta_confidence/uncertainty".to_string(),
                ));
            }
            Some(s.to_vec())
        } else {
            None
        };
        let uncs_vec = if outputs.len() >= 4 {
            let (_shape, s) = outputs[3]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Inference(e.to_string()))?;
            if s.len() != chunk || s.iter().any(|v| !v.is_finite()) {
                return Err(MlError::Inference(
                    "non-finite v2 meta_confidence/uncertainty".to_string(),
                ));
            }
            Some(s.to_vec())
        } else {
            None
        };
        for i in 0..chunk {
            results.push(V2Prediction {
                probabilities: [probs_vec[i * 3], probs_vec[i * 3 + 1], probs_vec[i * 3 + 2]],
                meta_confidence: metas_vec.as_ref().map(|v| v[i]),
                uncertainty: uncs_vec.as_ref().map(|v| v[i]),
            });
        }
        offset += chunk;
    }
    Ok(results)
}

fn run_session_batch(
    session: &mut Session,
    input_name: &str,
    data: &[f32],
    batch_size: usize,
) -> MlResult<Vec<f32>> {
    let shape = vec![batch_size, FEATURE_COUNT];
    let tensor = Tensor::<f32>::from_array((shape, data.to_vec()))
        .map_err(|e| MlError::Inference(e.to_string()))?;
    let inputs = ort::inputs![input_name => tensor];
    let outputs = session
        .run(inputs)
        .map_err(|e| MlError::Inference(e.to_string()))?;
    if outputs.len() < 2 {
        return Err(MlError::Inference(
            "expected [label, probabilities] ONNX outputs".to_string(),
        ));
    }
    let (_shape, probs) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| MlError::Inference(e.to_string()))?;
    Ok(probs.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_research_track_immediately() {
        let m = ModelVersion {
            version_id: "research_idx_v1".into(),
            model_type: "xgboost".into(),
            version_num: 1,
            track: ModelTrack::Research,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: 17,
            bundle_dir: "models/research_idx_v1".into(),
            manifest_sha256: "0".repeat(64),
            artifact_sha256: "0".repeat(64),
            feature_schema_hash: FeatureContract::V1Flat29.schema_hash().into(),
            created_at: "2026-12-28T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: String::new(),
        };
        let err = ProductionModel::load_verified(&m, Path::new("."), false)
            .err()
            .expect("must fail");
        assert!(matches!(err, MlError::ResearchTrackBlocked(_)));
    }

    #[test]
    fn manifest_v2_and_golden_v2_deserialize_without_v1_fields() {
        let manifest_json = format!(
            r#"{{
                "version_id": "neural_v003",
                "model_type": "neural",
                "track": "production",
                "runtime": {{
                    "opset_version": 15,
                    "seq_input_name": "seq_in",
                    "tab_input_name": "tab_in"
                }},
                "artifacts": {{ "model": {{ "path": "model.onnx", "sha256": "{}" }} }},
                "feature_contract": {{ "feature_schema_hash": "{}" }},
                "golden_verification": {{
                    "path": "golden_vectors.json",
                    "sha256": "{}",
                    "max_abs_tol": 1e-5,
                    "argmax_must_match": true
                }}
            }}"#,
            "a".repeat(64),
            v2::FEATURE_SCHEMA_HASH_V2,
            "b".repeat(64),
        );
        let m: Manifest = serde_json::from_str(&manifest_json).expect("v2 manifest deserializes");
        assert!(m.runtime.input_name.is_empty());
        assert_eq!(m.runtime.seq_input_name.as_deref(), Some("seq_in"));
        assert_eq!(m.runtime.tab_input_name.as_deref(), Some("tab_in"));

        let golden_json = format!(
            r#"{{
                "feature_schema_hash": "{}",
                "vectors": [{{
                    "seq_in": [[0.0]],
                    "tab_in": [1.0],
                    "expected_probabilities": [0.2, 0.3, 0.5],
                    "expected_label": 2
                }}]
            }}"#,
            v2::FEATURE_SCHEMA_HASH_V2,
        );
        let g: GoldenFile = serde_json::from_str(&golden_json).expect("v2 golden deserializes");
        assert!(g.vectors[0].input.is_empty());
        assert_eq!(g.vectors[0].seq_in.len(), 1);
        assert_eq!(g.vectors[0].tab_in.len(), 1);
    }

    #[test]
    fn rejects_unknown_schema_hash() {
        let dir = std::env::temp_dir().join(format!(
            "folium_ml_unknown_hash_{}",
            std::process::id()
        ));
        let bundle_dir = dir.join("models/bad_v001");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&bundle_dir).unwrap();
        let manifest_path = bundle_dir.join("manifest.json");
        std::fs::write(
            &manifest_path,
            format!(
                r#"{{
                    "version_id": "bad_v001",
                    "model_type": "neural",
                    "track": "production",
                    "runtime": {{ "opset_version": 15 }},
                    "artifacts": {{ "model": {{ "path": "model.onnx", "sha256": "{}" }} }},
                    "feature_contract": {{ "feature_schema_hash": "{}" }},
                    "golden_verification": {{
                        "path": "golden_vectors.json",
                        "sha256": "{}",
                        "max_abs_tol": 1e-5,
                        "argmax_must_match": true
                    }}
                }}"#,
                "a".repeat(64),
                "f".repeat(64),
                "b".repeat(64),
            ),
        )
        .unwrap();
        let manifest_sha = sha256_file(&manifest_path).unwrap();
        let model = ModelVersion {
            version_id: "bad_v001".into(),
            model_type: "neural".into(),
            version_num: 1,
            track: ModelTrack::Production,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: 15,
            bundle_dir: "models/bad_v001".into(),
            manifest_sha256: manifest_sha,
            artifact_sha256: "a".repeat(64),
            feature_schema_hash: "f".repeat(64),
            created_at: "2026-12-28T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: String::new(),
        };
        let err = ProductionModel::load_verified(&model, &dir, false)
            .err()
            .expect("unknown schema hash must fail");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(err, MlError::SchemaHashMismatch { .. }));
    }

    #[test]
    fn live_neural_v002_loads_v1_contract_and_blocks_predict_v2() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let artifacts_dir = root.join("artifacts");
        let manifest_path = artifacts_dir.join("models/neural_v002/manifest.json");
        if !manifest_path.is_file() || find_onnxruntime_dylib(&artifacts_dir).is_none() {
            return;
        }
        let manifest_sha = sha256_file(&manifest_path).unwrap();
        let manifest: Manifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let model = ModelVersion {
            version_id: manifest.version_id.clone(),
            model_type: manifest.model_type.clone(),
            version_num: 2,
            track: ModelTrack::Production,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: manifest.runtime.opset_version,
            bundle_dir: "models/neural_v002".into(),
            manifest_sha256: manifest_sha,
            artifact_sha256: manifest.artifacts.model.sha256.clone(),
            feature_schema_hash: manifest.feature_contract.feature_schema_hash.clone(),
            created_at: "2026-12-30T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: String::new(),
        };
        let prod = ProductionModel::load_verified(&model, &artifacts_dir, false)
            .expect("neural_v002 must load with v1 contract");
        assert_eq!(prod.contract(), FeatureContract::V1Flat29);
        let seq = vec![0.0_f32; v2::SEQ_LEN * v2::SEQ_CHANNELS];
        let tab = vec![0.0_f32; v2::TAB_DIM];
        assert!(matches!(
            prod.predict_v2(&seq, &tab),
            Err(MlError::Inference(_))
        ));
    }

    #[test]
    fn live_neural_v004_loads_v2_contract_and_predicts() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let artifacts_dir = root.join("artifacts");
        let bundle_dir = artifacts_dir.join("models/neural_v004");
        let manifest_path = bundle_dir.join("manifest.json");
        if !manifest_path.is_file() || find_onnxruntime_dylib(&artifacts_dir).is_none() {
            return;
        }
        let manifest_sha = sha256_file(&manifest_path).unwrap();
        let manifest: Manifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let model = ModelVersion {
            version_id: manifest.version_id.clone(),
            model_type: manifest.model_type.clone(),
            version_num: 4,
            track: ModelTrack::Production,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: manifest.runtime.opset_version,
            bundle_dir: "models/neural_v004".into(),
            manifest_sha256: manifest_sha,
            artifact_sha256: manifest.artifacts.model.sha256.clone(),
            feature_schema_hash: manifest.feature_contract.feature_schema_hash.clone(),
            created_at: "2027-01-01T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: String::new(),
        };
        let prod = ProductionModel::load_verified(&model, &artifacts_dir, false)
            .expect("neural_v004 must load with v2 contract and pass 48 golden vectors");
        assert_eq!(prod.contract(), FeatureContract::V2Foundation);

        let golden_path = bundle_dir.join(&manifest.golden_verification.path);
        let golden: GoldenFile =
            serde_json::from_str(&std::fs::read_to_string(&golden_path).unwrap()).unwrap();
        let vec0 = golden.vectors.first().expect("at least one golden vector");
        let seq_flat: Vec<f32> = vec0.seq_in.iter().flat_map(|r| r.iter().copied()).collect();
        let pred = prod
            .predict_v2(&seq_flat, &vec0.tab_in)
            .expect("predict_v2 must succeed on neural_v004");
        assert!(pred.probabilities.iter().all(|p| p.is_finite()));
        let sum: f32 = pred.probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "prob sum={sum}");
        for c in 0..3 {
            let diff = (pred.probabilities[c] - vec0.expected_probabilities[c]).abs();
            assert!(diff <= 1e-4, "class {c} diff={diff}");
        }
        assert!(pred.meta_confidence.is_some());
        assert!(pred.uncertainty.is_some());
    }

    #[test]
    fn predict_v2_batch_matches_single_and_rejects_bad_inputs() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let artifacts_dir = root.join("artifacts");
        let bundle_dir = artifacts_dir.join("models/neural_v004");
        if !bundle_dir.is_dir() || find_onnxruntime_dylib(&artifacts_dir).is_none() {
            return;
        }
        let manifest_path = bundle_dir.join("manifest.json");
        let manifest_sha = sha256_file(&manifest_path).unwrap();
        let manifest: Manifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let model = ModelVersion {
            version_id: manifest.version_id.clone(),
            model_type: manifest.model_type.clone(),
            version_num: 4,
            track: ModelTrack::Production,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: manifest.runtime.opset_version,
            bundle_dir: "models/neural_v004".into(),
            manifest_sha256: manifest_sha,
            artifact_sha256: manifest.artifacts.model.sha256.clone(),
            feature_schema_hash: manifest.feature_contract.feature_schema_hash.clone(),
            created_at: "2027-01-01T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: String::new(),
        };
        let prod = ProductionModel::load_verified(&model, &artifacts_dir, false)
            .expect("neural_v004 must load");
        let golden_path = bundle_dir.join(&manifest.golden_verification.path);
        let golden: GoldenFile =
            serde_json::from_str(&std::fs::read_to_string(&golden_path).unwrap()).unwrap();
        let take_n = golden.vectors.len().min(36);
        assert!(take_n >= 2);
        let mut seqs_flat = Vec::with_capacity(take_n * v2::SEQ_LEN * v2::SEQ_CHANNELS);
        let mut tabs_flat = Vec::with_capacity(take_n * v2::TAB_DIM);
        for v in &golden.vectors[..take_n] {
            seqs_flat.extend(v.seq_in.iter().flat_map(|r| r.iter().copied()));
            tabs_flat.extend_from_slice(&v.tab_in);
        }

        let batch_preds = prod
            .predict_v2_batch(&seqs_flat, &tabs_flat, take_n)
            .expect("predict_v2_batch must succeed across chunk boundary");
        assert_eq!(batch_preds.len(), take_n);

        for idx in [0, take_n - 1] {
            let v = &golden.vectors[idx];
            let seq_flat: Vec<f32> = v.seq_in.iter().flat_map(|r| r.iter().copied()).collect();
            let single = prod.predict_v2(&seq_flat, &v.tab_in).unwrap();
            for c in 0..3 {
                assert!(
                    (batch_preds[idx].probabilities[c] - single.probabilities[c]).abs() <= 1e-4,
                    "row {idx} class {c} batch mismatch"
                );
            }
            if let (Some(bm), Some(sm)) = (batch_preds[idx].meta_confidence, single.meta_confidence)
            {
                assert!((bm - sm).abs() <= 1e-4);
            }
            if let (Some(bu), Some(su)) = (batch_preds[idx].uncertainty, single.uncertainty) {
                assert!((bu - su).abs() <= 1e-4);
            }
        }

        // Invalid shapes rejected
        assert!(matches!(
            prod.predict_v2_batch(&seqs_flat[..seqs_flat.len() - 1], &tabs_flat, take_n),
            Err(MlError::Inference(_))
        ));
        assert!(matches!(
            prod.predict_v2_batch(&seqs_flat, &tabs_flat[..tabs_flat.len() - 1], take_n),
            Err(MlError::Inference(_))
        ));
        assert!(matches!(
            prod.predict_v2_batch(&seqs_flat, &tabs_flat, take_n + 1),
            Err(MlError::Inference(_))
        ));

        // Non-finite inputs rejected
        let mut bad_seq = seqs_flat.clone();
        bad_seq[0] = f32::NAN;
        assert!(matches!(
            prod.predict_v2_batch(&bad_seq, &tabs_flat, take_n),
            Err(MlError::Inference(_))
        ));
        let mut bad_tab = tabs_flat.clone();
        bad_tab[0] = f32::INFINITY;
        assert!(matches!(
            prod.predict_v2_batch(&seqs_flat, &bad_tab, take_n),
            Err(MlError::Inference(_))
        ));
    }
}
