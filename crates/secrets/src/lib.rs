//! Secret resolution. Secrets live in AWS SSM Parameter Store (SecureString),
//! referenced by parameter name from `strategies.json` — never in the repo.
//!
//! For local development and tests, an environment variable derived from the
//! parameter name takes precedence: `/drover/example/alpaca-key` resolves
//! from `DROVER_EXAMPLE_ALPACA_KEY` first, then SSM.

use std::collections::HashMap;
use tokio::sync::Mutex;

/// Looks secrets up by SSM parameter name, environment first, and caches them
/// for the life of the process.
pub struct SecretsResolver {
    ssm: Option<aws_sdk_ssm::Client>,
    cache: Mutex<HashMap<String, String>>,
}

/// Environment-variable fallback key for an SSM parameter name: the name
/// without its leading slash, uppercased, with every other character an
/// underscore.
pub fn env_key_for(param_name: &str) -> String {
    param_name
        .trim_start_matches('/')
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

impl SecretsResolver {
    /// Resolver backed by SSM (deployed path).
    pub async fn new() -> Self {
        let aws_config = aws_config::load_defaults(aws_config::BehaviorVersion::latest()).await;
        Self {
            ssm: Some(aws_sdk_ssm::Client::new(&aws_config)),
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Env-only resolver (tests / local runs without AWS).
    pub fn env_only() -> Self {
        Self {
            ssm: None,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Resolves a secret by SSM parameter name, fail-fast when missing.
    /// The resolved value is cached for the lifetime of the process.
    pub async fn resolve(&self, param_name: &str) -> anyhow::Result<String> {
        {
            let cache = self.cache.lock().await;
            if let Some(value) = cache.get(param_name) {
                return Ok(value.clone());
            }
        }

        let value = self.lookup(param_name).await?;
        self.cache
            .lock()
            .await
            .insert(param_name.to_string(), value.clone());
        Ok(value)
    }

    async fn lookup(&self, param_name: &str) -> anyhow::Result<String> {
        let env_key = env_key_for(param_name);
        if let Ok(value) = std::env::var(&env_key) {
            if !value.is_empty() {
                tracing::debug!("resolved secret {param_name} from env {env_key}");
                return Ok(value);
            }
        }

        let Some(ssm) = &self.ssm else {
            anyhow::bail!("secret {param_name} not found (env {env_key} unset, no SSM client)");
        };

        let response = ssm
            .get_parameter()
            .name(param_name)
            .with_decryption(true)
            .send()
            .await
            // The SDK error's own Display is only its kind ("service error");
            // DisplayErrorContext adds the cause, such as ParameterNotFound or
            // AccessDeniedException.
            .map_err(|e| {
                anyhow::anyhow!(
                    "SSM get_parameter {param_name} failed: {}",
                    aws_sdk_ssm::error::DisplayErrorContext(&e)
                )
            })?;

        response
            .parameter
            .and_then(|p| p.value)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| anyhow::anyhow!("SSM parameter {param_name} has no value"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_key_mapping() {
        assert_eq!(
            env_key_for("/drover/example/alpaca-key"),
            "DROVER_EXAMPLE_ALPACA_KEY"
        );
        assert_eq!(
            env_key_for("/drover/email/app-password"),
            "DROVER_EMAIL_APP_PASSWORD"
        );
        assert_eq!(env_key_for("plain-name"), "PLAIN_NAME");
    }

    #[tokio::test]
    async fn resolves_from_env_and_caches() {
        std::env::set_var("DROVER_TEST_SECRET_ONE", "hunter2");
        let resolver = SecretsResolver::env_only();
        assert_eq!(
            resolver.resolve("/drover/test/secret-one").await.unwrap(),
            "hunter2"
        );
        // Cached: removing the env var no longer matters.
        std::env::remove_var("DROVER_TEST_SECRET_ONE");
        assert_eq!(
            resolver.resolve("/drover/test/secret-one").await.unwrap(),
            "hunter2"
        );
    }

    #[tokio::test]
    async fn fails_fast_when_missing() {
        let resolver = SecretsResolver::env_only();
        let err = resolver.resolve("/drover/test/missing").await.unwrap_err();
        assert!(err.to_string().contains("/drover/test/missing"));
    }
}
