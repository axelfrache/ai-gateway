package config

import "testing"

func TestFromEnvLoadsMCPServers(t *testing.T) {
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	t.Setenv("GEMINI_API_KEY", "gemini-key")
	t.Setenv("MCP_SERVERS", "kube=http://mcp-kube.ai.svc.cluster.local/mcp,filesystem=http://fs/mcp")
	t.Setenv("MCP_BEARER_TOKENS", "kube=kube-token")
	t.Setenv("MCP_ALLOWED_TOOLS", "kube__get*")
	t.Setenv("MCP_DENIED_TOOLS", "kube__get_secret*")
	t.Setenv("MCP_MAX_TOOL_ROUNDS", "3")
	t.Setenv("MCP_TOOL_TIMEOUT_SECONDS", "7")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}

	if len(cfg.MCPServers) != 2 {
		t.Fatalf("expected 2 MCP servers, got %d", len(cfg.MCPServers))
	}
	if cfg.MCPServers[0].Name != "kube" || cfg.MCPServers[0].BearerToken != "kube-token" {
		t.Fatalf("unexpected first MCP server: %#v", cfg.MCPServers[0])
	}
	if cfg.MCPMaxToolRounds != 3 || cfg.MCPToolTimeout.Seconds() != 7 {
		t.Fatalf("unexpected MCP limits: %#v", cfg)
	}
	if len(cfg.MCPAllowedTools) != 1 || cfg.MCPAllowedTools[0] != "kube__get*" {
		t.Fatalf("unexpected allowed tools: %#v", cfg.MCPAllowedTools)
	}
	if len(cfg.MCPDeniedTools) != 1 || cfg.MCPDeniedTools[0] != "kube__get_secret*" {
		t.Fatalf("unexpected denied tools: %#v", cfg.MCPDeniedTools)
	}
}

func TestFromEnvDefaultsJSONModelFallbacksToModelFallbacks(t *testing.T) {
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	t.Setenv("GEMINI_API_KEY", "gemini-key")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}

	if len(cfg.JSONModelFallbacks) != len(cfg.ModelFallbacks) {
		t.Fatalf("expected JSON_MODEL_FALLBACKS to default to MODEL_FALLBACKS, got %#v vs %#v", cfg.JSONModelFallbacks, cfg.ModelFallbacks)
	}
}

func TestFromEnvLoadsJSONModelFallbacksOverride(t *testing.T) {
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	t.Setenv("GEMINI_API_KEY", "gemini-key")
	t.Setenv("JSON_MODEL_FALLBACKS", "gemini:gemini-3.6-flash,mistral:mistral-small-latest")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}

	if len(cfg.JSONModelFallbacks) != 2 || cfg.JSONModelFallbacks[1] != "mistral:mistral-small-latest" {
		t.Fatalf("unexpected JSON model fallbacks: %#v", cfg.JSONModelFallbacks)
	}
}

func TestFromEnvRejectsInvalidMCPServer(t *testing.T) {
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	t.Setenv("GEMINI_API_KEY", "gemini-key")
	t.Setenv("MCP_SERVERS", "kube")

	_, err := FromEnv()
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFromEnvLeavesRoutingOffByDefault(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "key")
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	for _, key := range []string{"ROUTES", "TOOL_ROUTES", "MODEL_TOKEN_LIMITS", "MCP_STICKY_MODEL"} {
		t.Setenv(key, "")
	}

	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Routes) != 0 || len(cfg.ToolRoutes) != 0 || len(cfg.ModelTokenLimits) != 0 || cfg.MCPStickyModel {
		t.Fatalf("expected routing to be off, got %#v", cfg)
	}
}

func TestFromEnvLoadsRouting(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "key")
	t.Setenv("GATEWAY_API_KEYS", "gateway-key")
	t.Setenv("ROUTES", "heavy=gemini:gemini-3.6-flash | openrouter:z-ai/glm-5.2:free; light=mistral:ministral-3b-latest;")
	t.Setenv("TOOL_ROUTES", "emit_flow_draft=heavy, kube__*=light")
	t.Setenv("MODEL_TOKEN_LIMITS", "groq:openai/gpt-oss-20b=8000")
	t.Setenv("MCP_STICKY_MODEL", "true")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Routes) != 2 || cfg.Routes[0].Name != "heavy" || len(cfg.Routes[0].Models) != 2 ||
		cfg.Routes[0].Models[1] != "openrouter:z-ai/glm-5.2:free" || cfg.Routes[1].Models[0] != "mistral:ministral-3b-latest" {
		t.Fatalf("unexpected routes: %#v", cfg.Routes)
	}
	if len(cfg.ToolRoutes) != 2 || cfg.ToolRoutes[0] != (ToolRoute{Pattern: "emit_flow_draft", Route: "heavy"}) ||
		cfg.ToolRoutes[1] != (ToolRoute{Pattern: "kube__*", Route: "light"}) {
		t.Fatalf("unexpected tool routes: %#v", cfg.ToolRoutes)
	}
	if cfg.ModelTokenLimits["groq:openai/gpt-oss-20b"] != 8000 || !cfg.MCPStickyModel {
		t.Fatalf("unexpected limits or sticky flag: %#v", cfg)
	}
}

func TestFromEnvRejectsInvalidRouting(t *testing.T) {
	for key, value := range map[string]string{
		"ROUTES":             "heavy",
		"TOOL_ROUTES":        "emit_flow_draft",
		"MODEL_TOKEN_LIMITS": "groq:x=lots",
		"MCP_STICKY_MODEL":   "maybe",
	} {
		t.Run(key, func(t *testing.T) {
			t.Setenv("GEMINI_API_KEY", "key")
			t.Setenv("GATEWAY_API_KEYS", "gateway-key")
			t.Setenv(key, value)
			if _, err := FromEnv(); err == nil {
				t.Fatalf("expected %s=%q to be rejected", key, value)
			}
		})
	}
}
