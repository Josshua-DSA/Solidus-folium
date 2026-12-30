use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use folium_domain::{ModelTrack, ModelVersion};
use folium_features::{FEATURE_COUNT, FEATURE_SCHEMA_HASH};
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
    pub input_name: String,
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
    input: Vec<f32>,
    expected_probabilities: Vec<f32>,
    expected_label: i64,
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
    input_name: String,
    session: Mutex<Session>,
}

impl ProductionModel {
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
        if manifest.feature_contract.feature_schema_hash != FEATURE_SCHEMA_HASH {
            return Err(MlError::SchemaHashMismatch {
                expected: FEATURE_SCHEMA_HASH.to_string(),
                actual: manifest.feature_contract.feature_schema_hash,
            });
        }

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
        if golden.feature_schema_hash != FEATURE_SCHEMA_HASH {
            return Err(MlError::SchemaHashMismatch {
                expected: FEATURE_SCHEMA_HASH.to_string(),
                actual: golden.feature_schema_hash,
            });
        }

        let env = ensure_ort_initialized(artifacts_dir)?;
        let mut session = Session::builder(env)
            .map_err(|e| MlError::Inference(e.to_string()))?
            .commit_from_file(&onnx_path)
            .map_err(|e| MlError::Inference(e.to_string()))?;

        // Run startup golden vector verification
        let mut max_diff = 0.0_f32;
        for vec_item in &golden.vectors {
            if vec_item.input.len() != FEATURE_COUNT || vec_item.expected_probabilities.len() != 3 {
                return Err(MlError::Inference("invalid golden vector shape".to_string()));
            }
            let probs = run_session_batch(
                &mut session,
                &manifest.runtime.input_name,
                &vec_item.input,
                1,
            )?;
            let mut best_idx = 0usize;
            for c in 0..3 {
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

        Ok(Self {
            version_id: manifest.version_id,
            model_type: manifest.model_type,
            opset_version: manifest.runtime.opset_version,
            input_name: manifest.runtime.input_name,
            session: Mutex::new(session),
        })
    }

    pub fn predict_single(&self, features: &[f64; FEATURE_COUNT]) -> MlResult<[f32; 3]> {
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
            feature_schema_hash: FEATURE_SCHEMA_HASH.into(),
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
}
