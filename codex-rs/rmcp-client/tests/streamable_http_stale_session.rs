use std::net::TcpListener;
use std::time::Duration;

use codex_rmcp_client::ElicitationAction;
use codex_rmcp_client::ElicitationResponse;
use codex_rmcp_client::OAuthCredentialsStoreMode;
use codex_rmcp_client::RmcpClient;
use codex_utils_cargo_bin::cargo_bin;
use futures::FutureExt;
use pretty_assertions::assert_eq;
use rmcp::model::CallToolResult;
use rmcp::model::ClientCapabilities;
use rmcp::model::ElicitationCapability;
use rmcp::model::FormElicitationCapability;
use rmcp::model::Implementation;
use rmcp::model::InitializeRequestParams;
use rmcp::model::ProtocolVersion;
use serde_json::json;
use tokio::net::TcpStream;
use tokio::process::Command;
use tokio::time::Instant;
use tokio::time::sleep;

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn streamable_http_client_recovers_after_stale_session_response() -> anyhow::Result<()> {
    let rmcp_http_server_bin = cargo_bin("test_streamable_http_server")?;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    drop(listener);
    let bind_addr = format!("127.0.0.1:{port}");
    let server_url = format!("http://{bind_addr}/mcp");

    let mut http_server_child = Command::new(rmcp_http_server_bin)
        .kill_on_drop(true)
        .env("MCP_STREAMABLE_HTTP_BIND_ADDR", &bind_addr)
        .env("MCP_FORCE_STALE_SESSION_AT_POST_NUMBER", "3")
        .spawn()?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = http_server_child.try_wait()? {
            return Err(anyhow::anyhow!(
                "streamable HTTP server exited early with status {status}"
            ));
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(anyhow::anyhow!(
                "timed out waiting for streamable HTTP server at {bind_addr}"
            ));
        }

        match tokio::time::timeout(remaining, TcpStream::connect(&bind_addr)).await {
            Ok(Ok(_)) => break,
            Ok(Err(_)) => {}
            Err(_) => {
                return Err(anyhow::anyhow!(
                    "timed out waiting for streamable HTTP server at {bind_addr}: connect call timed out"
                ));
            }
        }

        sleep(Duration::from_millis(50)).await;
    }

    let client = RmcpClient::new_streamable_http_client(
        "rmcp_http_stale_session",
        &server_url,
        None,
        None,
        None,
        OAuthCredentialsStoreMode::File,
    )
    .await?;

    client
        .initialize(
            InitializeRequestParams {
                meta: None,
                capabilities: ClientCapabilities {
                    experimental: None,
                    extensions: None,
                    roots: None,
                    sampling: None,
                    elicitation: Some(ElicitationCapability {
                        form: Some(FormElicitationCapability {
                            schema_validation: None,
                        }),
                        url: None,
                    }),
                    tasks: None,
                },
                client_info: Implementation {
                    name: "codex-test".into(),
                    version: "0.0.0-test".into(),
                    title: Some("Codex rmcp stale session test".into()),
                    description: None,
                    icons: None,
                    website_url: None,
                },
                protocol_version: ProtocolVersion::V_2025_06_18,
            },
            Some(Duration::from_secs(5)),
            Box::new(|_, _| {
                async {
                    Ok(ElicitationResponse {
                        action: ElicitationAction::Accept,
                        content: Some(json!({})),
                    })
                }
                .boxed()
            }),
        )
        .await?;

    let listed_tools = client
        .list_tools(None, Some(Duration::from_secs(5)))
        .await?;
    let listed_tool_names = listed_tools
        .tools
        .into_iter()
        .map(|tool| tool.name.to_string())
        .collect::<Vec<_>>();
    assert_eq!(listed_tool_names, vec!["echo".to_string()]);

    let call_result = client
        .call_tool(
            "echo".to_string(),
            Some(json!({ "message": "ping" })),
            Some(Duration::from_secs(5)),
        )
        .await?;
    assert_eq!(
        call_result,
        CallToolResult {
            content: Vec::new(),
            structured_content: Some(json!({
                "echo": "ECHOING: ping",
                "env": null,
            })),
            is_error: Some(false),
            meta: None,
        }
    );

    let listed_tools_after = client
        .list_tools(None, Some(Duration::from_secs(5)))
        .await?;
    let listed_tool_names_after = listed_tools_after
        .tools
        .into_iter()
        .map(|tool| tool.name.to_string())
        .collect::<Vec<_>>();
    assert_eq!(listed_tool_names_after, vec!["echo".to_string()]);

    match http_server_child.try_wait() {
        Ok(Some(_)) => {}
        Ok(None) => {
            let _ = http_server_child.kill().await;
        }
        Err(error) => {
            eprintln!("failed to check streamable http server status: {error}");
            let _ = http_server_child.kill().await;
        }
    }
    if let Err(error) = http_server_child.wait().await {
        eprintln!("failed to await streamable http server shutdown: {error}");
    }

    Ok(())
}
