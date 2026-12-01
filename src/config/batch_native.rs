//! Path-independent validation for native batch jobs.

use crate::error::ConfigError;

use super::schema::{Config, MatchMethod};

/// Validated matching configuration for the initial native, in-memory batch API.
///
/// Construct from deserialized configuration; dataset paths and output bindings
/// are not required. Embeddings require an explicit local or remote encoder.
/// File persistence, hooks and scoring evidence remain unsupported.
#[derive(Debug)]
pub struct BatchJob {
    config: Config,
}

impl BatchJob {
    /// Apply the normal matching defaults, derivations and semantic validation.
    /// No file is opened and no placeholder path is synthesized. Dataset paths,
    /// CrossMap bindings and output paths are ignored: this job always starts
    /// with empty state and uses only the supplied native sources and sinks.
    pub fn new(mut config: Config) -> Result<Self, ConfigError> {
        if config
            .match_fields
            .iter()
            .any(|f| f.method == MatchMethod::Embedding)
        {
            super::validation::validate_embeddings_source(
                &config.embeddings.model,
                config.embeddings.remote_encoder_cmd.as_deref(),
            )?;
        }
        if config.batch.db_path.is_some()
            || config.scoring_log.enabled
            || config.hooks.command.is_some()
            || config.exclusions.path.is_some()
            || config.synonym_dictionary.is_some()
        {
            return Err(ConfigError::InvalidValue {
                field: "native batch".into(),
                message: "Native batch supports memory jobs without scoring evidence, hooks or file exclusions".into(),
            });
        }
        super::defaults::normalise_blocking(&mut config);
        super::defaults::apply_defaults(&mut config);
        super::validation::validate_native(&config)?;
        super::derivation::derive_bm25_fields(&mut config);
        super::derivation::derive_synonym_fields(&mut config);
        super::derivation::derive_required_fields(&mut config);
        super::validation::validate_field_names(&config)?;
        Ok(Self { config })
    }

    /// Borrow the validated matching configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config() -> Result<Config, serde_yaml::Error> {
        serde_yaml::from_str(
            r#"
job: { name: native }
datasets:
  a: { id_field: id }
  b: { id_field: id }
vector_backend: flat
match_fields: [{ field_a: name, field_b: name, method: exact, weight: 1.0 }]
thresholds: { auto_match: 0.9, review_floor: 0.5 }
"#,
        )
    }

    #[test]
    fn embeddings_require_explicit_source_not_cache_paths() -> Result<(), Box<dyn std::error::Error>>
    {
        for remote in [false, true] {
            let mut config = make_config()?;
            config.match_fields[0].method = MatchMethod::Embedding;
            if remote {
                config.embeddings.remote_encoder_cmd = Some("python3 encoder.py".into());
                config.performance.encoder_pool_size = Some(1);
            } else {
                config.embeddings.model = "explicit-model".into();
            }
            let job = BatchJob::new(config)?;
            assert!(
                job.config().embeddings.a_cache_dir.is_empty(),
                "cache remains optional"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_unsupported_scope_and_invalid_semantics() -> Result<(), Box<dyn std::error::Error>> {
        let config = make_config()?;
        let job = BatchJob::new(config)?;
        assert!(
            job.config().embeddings.a_cache_dir.is_empty(),
            "no fake cache path"
        );
        assert!(
            job.config().cross_map.path.is_none(),
            "no fake CrossMap path"
        );
        for case in 0..4 {
            let mut config = make_config()?;
            match case {
                0 => config.match_fields[0].method = MatchMethod::Embedding,
                1 => config.scoring_log.enabled = true,
                2 => config.batch.db_path = Some("scratch.db".into()),
                _ => config.thresholds.auto_match = 0.1,
            }
            assert!(
                BatchJob::new(config).is_err(),
                "invalid native case {case} rejected"
            );
        }
        Ok(())
    }
}
