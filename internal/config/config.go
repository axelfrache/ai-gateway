package config

import (
	"errors"
	"os"
	"strconv"
	"strings"
	"time"
)

const defaultGeminiAPIBaseURL = "https://generativelanguage.googleapis.com/v1beta"
const defaultGroqAPIBaseURL = "https://api.groq.com/openai/v1"
const defaultMistralAPIBaseURL = "https://api.mistral.ai/v1"
const defaultOpenRouterAPIBaseURL = "https://openrouter.ai/api/v1"

var defaultModelFallbacks = []string{
	"gemini:gemini-3.6-flash",
	"gemini:gemini-3.5-flash",
	"gemini:gemma-4-31b-it",
	"gemini:gemma-4-26b-a4b-it",
	"gemini:gemini-3.5-flash-lite",
	"gemini:gemini-3.1-flash-lite",
	"groq:openai/gpt-oss-120b",
	"groq:openai/gpt-oss-20b",
	"mistral:mistral-small-latest",
	"mistral:ministral-8b-latest",
	"mistral:ministral-3b-latest",
	"openrouter:openrouter/free",
}

var defaultToolModelFallbacks = []string{
	"gemini:gemini-3.6-flash",
	"gemini:gemini-3.5-flash",
	"groq:openai/gpt-oss-120b",
	"groq:openai/gpt-oss-20b",
	"gemini:gemini-3.5-flash-lite",
	"gemini:gemini-3.1-flash-lite",
	"mistral:mistral-small-latest",
	"mistral:ministral-8b-latest",
	"mistral:ministral-3b-latest",
	"openrouter:openrouter/free",
	"openrouter:z-ai/glm-5.2:free",
	"openrouter:google/gemma-4-31b-it:free",
	"openrouter:google/gemma-4-26b-a4b-it:free",
	"openrouter:openai/gpt-oss-20b:free",
}

type Config struct {
	ServerAddr         string
	GatewayAPIKeys     []string
	GeminiAPIKey       string
	GeminiBaseURL      string
	GroqAPIKey         string
	GroqBaseURL        string
	MistralAPIKey      string
	MistralBaseURL     string
	OpenRouterAPIKey   string
	OpenRouterBaseURL  string
	ModelFallbacks     []string
	ToolModelFallbacks []string
	JSONModelFallbacks []string
	Routes             []Route
	ToolRoutes         []ToolRoute
	ModelTokenLimits   map[string]int
	MCPStickyModel     bool
	MCPServers         []MCPServer
	MCPAllowedTools    []string
	MCPDeniedTools     []string
	MCPProtocolVersion string
	MCPMaxToolRounds   int
	MCPToolTimeout     time.Duration
	RequestTimeout     time.Duration
	TotalTimeout       time.Duration
}

// Route is a named fallback chain, selectable as the model "ai-gateway:<Name>".
type Route struct {
	Name   string
	Models []string
}

// ToolRoute sends requests carrying a tool that matches Pattern to Route.
type ToolRoute struct {
	Pattern string
	Route   string
}

type MCPServer struct {
	Name        string
	URL         string
	BearerToken string
}

func FromEnv() (Config, error) {
	timeoutSeconds, err := intFromEnv("REQUEST_TIMEOUT_SECONDS", 45)
	if err != nil {
		return Config{}, err
	}
	// The whole request, fallback chain included — REQUEST_TIMEOUT_SECONDS only bounds
	// one attempt, so without this the worst case is that timeout times the chain length.
	totalSeconds, err := intFromEnv("TOTAL_TIMEOUT_SECONDS", 120)
	if err != nil {
		return Config{}, err
	}
	mcpMaxToolRounds, err := intFromEnv("MCP_MAX_TOOL_ROUNDS", 4)
	if err != nil {
		return Config{}, err
	}
	mcpToolTimeoutSeconds, err := intFromEnv("MCP_TOOL_TIMEOUT_SECONDS", 20)
	if err != nil {
		return Config{}, err
	}

	mcpBearerTokens, err := pairsFromEnv("MCP_BEARER_TOKENS")
	if err != nil {
		return Config{}, err
	}
	mcpServers, err := mcpServersFromEnv("MCP_SERVERS", mcpBearerTokens)
	if err != nil {
		return Config{}, err
	}

	routes, err := routesFromEnv("ROUTES")
	if err != nil {
		return Config{}, err
	}
	toolRoutes, err := toolRoutesFromEnv("TOOL_ROUTES")
	if err != nil {
		return Config{}, err
	}
	modelTokenLimits, err := limitsFromEnv("MODEL_TOKEN_LIMITS")
	if err != nil {
		return Config{}, err
	}
	mcpStickyModel, err := boolFromEnv("MCP_STICKY_MODEL", false)
	if err != nil {
		return Config{}, err
	}

	cfg := Config{
		ServerAddr:       stringFromEnv("SERVER_ADDR", ":8080"),
		GatewayAPIKeys:   csvFromEnv("GATEWAY_API_KEYS", csvFromEnv("GATEWAY_API_KEY", nil)),
		GeminiAPIKey:     os.Getenv("GEMINI_API_KEY"),
		GeminiBaseURL:    strings.TrimRight(stringFromEnv("GEMINI_API_BASE_URL", defaultGeminiAPIBaseURL), "/"),
		GroqAPIKey:       os.Getenv("GROQ_API_KEY"),
		GroqBaseURL:      strings.TrimRight(stringFromEnv("GROQ_API_BASE_URL", defaultGroqAPIBaseURL), "/"),
		MistralAPIKey:    os.Getenv("MISTRAL_API_KEY"),
		MistralBaseURL:   strings.TrimRight(stringFromEnv("MISTRAL_API_BASE_URL", defaultMistralAPIBaseURL), "/"),
		OpenRouterAPIKey: os.Getenv("OPENROUTER_API_KEY"),
		OpenRouterBaseURL: strings.TrimRight(
			stringFromEnv("OPENROUTER_API_BASE_URL", defaultOpenRouterAPIBaseURL),
			"/",
		),
		ModelFallbacks:     csvFromEnv("MODEL_FALLBACKS", csvFromEnv("GEMINI_MODEL_FALLBACKS", defaultModelFallbacks)),
		ToolModelFallbacks: csvFromEnv("TOOL_MODEL_FALLBACKS", defaultToolModelFallbacks),
		JSONModelFallbacks: csvFromEnv("JSON_MODEL_FALLBACKS", defaultModelFallbacks),
		Routes:             routes,
		ToolRoutes:         toolRoutes,
		ModelTokenLimits:   modelTokenLimits,
		MCPStickyModel:     mcpStickyModel,
		MCPServers:         mcpServers,
		MCPAllowedTools:    csvFromEnv("MCP_ALLOWED_TOOLS", nil),
		MCPDeniedTools:     csvFromEnv("MCP_DENIED_TOOLS", nil),
		MCPProtocolVersion: stringFromEnv("MCP_PROTOCOL_VERSION", "2025-11-25"),
		MCPMaxToolRounds:   mcpMaxToolRounds,
		MCPToolTimeout:     time.Duration(mcpToolTimeoutSeconds) * time.Second,
		RequestTimeout:     time.Duration(timeoutSeconds) * time.Second,
		TotalTimeout:       totalTimeout(timeoutSeconds, totalSeconds),
	}

	if cfg.GeminiAPIKey == "" && cfg.GroqAPIKey == "" && cfg.MistralAPIKey == "" && cfg.OpenRouterAPIKey == "" {
		return Config{}, errors.New("at least one provider API key is required")
	}
	if len(cfg.GatewayAPIKeys) == 0 {
		return Config{}, errors.New("GATEWAY_API_KEYS is required")
	}

	return cfg, nil
}

func stringFromEnv(key, fallback string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	return value
}

func intFromEnv(key string, fallback int) (int, error) {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback, nil
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return 0, err
	}
	return parsed, nil
}

func boolFromEnv(key string, fallback bool) (bool, error) {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback, nil
	}
	parsed, err := strconv.ParseBool(value)
	if err != nil {
		return false, errors.New(key + " must be true or false")
	}
	return parsed, nil
}

// routesFromEnv parses "name=model|model;name=model". Routes are separated
// by ";" and their models by "|" because model ids already use ":" and ",".
func routesFromEnv(key string) ([]Route, error) {
	var routes []Route
	for _, entry := range strings.Split(os.Getenv(key), ";") {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		name, chain, ok := strings.Cut(entry, "=")
		name = strings.TrimSpace(name)
		if !ok || name == "" {
			return nil, errors.New(key + " entries must use name=model|model")
		}
		var models []string
		for _, model := range strings.Split(chain, "|") {
			if model = strings.TrimSpace(model); model != "" {
				models = append(models, model)
			}
		}
		if len(models) == 0 {
			return nil, errors.New(key + " route " + name + " has no model")
		}
		routes = append(routes, Route{Name: name, Models: models})
	}
	return routes, nil
}

// toolRoutesFromEnv parses "pattern=route,pattern=route", keeping the order:
// the first matching rule wins.
func toolRoutesFromEnv(key string) ([]ToolRoute, error) {
	var rules []ToolRoute
	for _, entry := range csvFromEnv(key, nil) {
		pattern, route, ok := strings.Cut(entry, "=")
		pattern = strings.TrimSpace(pattern)
		route = strings.TrimSpace(route)
		if !ok || pattern == "" || route == "" {
			return nil, errors.New(key + " entries must use non-empty pattern=route")
		}
		rules = append(rules, ToolRoute{Pattern: pattern, Route: route})
	}
	return rules, nil
}

func limitsFromEnv(key string) (map[string]int, error) {
	pairs, err := pairsFromEnv(key)
	if err != nil {
		return nil, err
	}
	limits := make(map[string]int, len(pairs))
	for model, value := range pairs {
		limit, err := strconv.Atoi(value)
		if err != nil || limit <= 0 {
			return nil, errors.New(key + " limit for " + model + " must be a positive integer")
		}
		limits[model] = limit
	}
	return limits, nil
}

func csvFromEnv(key string, fallback []string) []string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return append([]string(nil), fallback...)
	}

	parts := strings.Split(value, ",")
	result := make([]string, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part != "" {
			result = append(result, part)
		}
	}
	if len(result) == 0 {
		return append([]string(nil), fallback...)
	}
	return result
}

func pairsFromEnv(key string) (map[string]string, error) {
	pairs := map[string]string{}
	for _, entry := range csvFromEnv(key, nil) {
		name, value, ok := strings.Cut(entry, "=")
		if !ok {
			return nil, errors.New(key + " entries must use name=value")
		}
		name = strings.TrimSpace(name)
		value = strings.TrimSpace(value)
		if name == "" || value == "" {
			return nil, errors.New(key + " entries must use non-empty name=value")
		}
		pairs[name] = value
	}
	return pairs, nil
}

func mcpServersFromEnv(key string, bearerTokens map[string]string) ([]MCPServer, error) {
	entries := csvFromEnv(key, nil)
	servers := make([]MCPServer, 0, len(entries))
	for _, entry := range entries {
		name, url, ok := strings.Cut(entry, "=")
		if !ok {
			return nil, errors.New(key + " entries must use name=url")
		}
		name = strings.TrimSpace(name)
		url = strings.TrimSpace(url)
		if name == "" || url == "" {
			return nil, errors.New(key + " entries must use non-empty name=url")
		}
		servers = append(servers, MCPServer{
			Name:        name,
			URL:         strings.TrimRight(url, "/"),
			BearerToken: bearerTokens[name],
		})
	}
	return servers, nil
}

// totalTimeout keeps the overall budget at or above a single attempt's, since a total
// smaller than one attempt would cut every request before its first model can answer.
func totalTimeout(requestSeconds, totalSeconds int) time.Duration {
	if totalSeconds < requestSeconds {
		totalSeconds = requestSeconds
	}
	return time.Duration(totalSeconds) * time.Second
}
