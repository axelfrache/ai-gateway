package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/frachea/ai-gateway/internal/application"
	"github.com/frachea/ai-gateway/internal/domain"
)

func TestGenerateEndpoint(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini-3.7-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"prompt": "hello",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/generate", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result domain.GenerateResult
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.Model != "gemini-3.7-flash" {
		t.Fatalf("expected model gemini-3.7-flash, got %q", result.Model)
	}
	if result.Text != "ok" {
		t.Fatalf("expected text ok, got %q", result.Text)
	}
}

func TestGenerateEndpointRequiresAPIKey(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini-3.7-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"prompt": "hello",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/generate", bytes.NewReader(body))
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected status 401, got %d: %s", rec.Code, rec.Body.String())
	}
}

func TestGenerateEndpointAcceptsXAPIKey(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini-3.7-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"prompt": "hello",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/generate", bytes.NewReader(body))
	req.Header.Set("X-API-Key", "test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
}

func TestGenerateEndpointAcceptsModelOverride(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini-3.7-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"prompt": "hello",
		"model":  "groq:openai/gpt-oss-20b",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/generate", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result domain.GenerateResult
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.Model != "groq:openai/gpt-oss-20b" {
		t.Fatalf("expected override model, got %q", result.Model)
	}
}

func TestModelsEndpoint(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Models []domain.ModelInfo `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Models) != 5 {
		t.Fatalf("expected 3 aliases + 2 real models, got %d: %#v", len(result.Models), result.Models)
	}
	if result.Models[0].Name != application.AliasAuto || result.Models[0].Provider != "ai-gateway" {
		t.Fatalf("unexpected first model: %#v", result.Models[0])
	}

	byName := map[string]domain.ModelInfo{}
	for _, model := range result.Models {
		byName[model.Name] = model
	}
	if real := byName["gemini:gemini-3.6-flash"]; real.Provider != "gemini" || real.Model != "gemini-3.6-flash" {
		t.Fatalf("unexpected real model: %#v", real)
	}
}

func TestModelsEndpointIncludesOpenAIShape(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Object string `json:"object"`
		Data   []struct {
			ID      string `json:"id"`
			Object  string `json:"object"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.Object != "list" {
		t.Fatalf("expected object list, got %q", result.Object)
	}
	if len(result.Data) != 4 {
		t.Fatalf("expected 3 aliases + 1 real model, got %d: %#v", len(result.Data), result.Data)
	}
	found := false
	for _, model := range result.Data {
		if model.ID == "gemini:gemini-3.6-flash" && model.Object == "model" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected real model in OpenAI model data: %#v", result.Data)
	}
}

func TestCheckModelsEndpoint(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"models": []string{"groq:openai/gpt-oss-20b"},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/models/check", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Models []domain.ModelCheck `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Models) != 1 {
		t.Fatalf("expected 1 model check, got %d", len(result.Models))
	}
	if result.Models[0].Status != "available" {
		t.Fatalf("expected available model, got %#v", result.Models[0])
	}
}

func TestOllamaTagsEndpoint(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	req := httptest.NewRequest(http.MethodGet, "/api/tags", nil)
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Models []struct {
			Name    string `json:"name"`
			Model   string `json:"model"`
			Details struct {
				Format   string   `json:"format"`
				Family   string   `json:"family"`
				Families []string `json:"families"`
			} `json:"details"`
		} `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Models) != 5 {
		t.Fatalf("expected 3 aliases + 2 real models, got %d: %#v", len(result.Models), result.Models)
	}
	if result.Models[0].Name != application.AliasAuto || result.Models[0].Model != application.AliasAuto {
		t.Fatalf("unexpected first model: %#v", result.Models[0])
	}
	if result.Models[0].Details.Format != "remote" || result.Models[0].Details.Family != "ai-gateway" {
		t.Fatalf("unexpected alias model details: %#v", result.Models[0].Details)
	}

	found := false
	for _, model := range result.Models {
		if model.Name == "gemini:gemini-3.6-flash" && model.Details.Family == "gemini" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected real gemini model in tags, got %#v", result.Models)
	}
}

func TestOllamaGenerateEndpoint(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	stream := false
	body, err := json.Marshal(map[string]any{
		"model":  "groq:openai/gpt-oss-20b",
		"prompt": "hello",
		"system": "answer briefly",
		"stream": stream,
		"format": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"answer": map[string]any{"type": "string"},
			},
		},
		"options": map[string]any{
			"temperature": 0.3,
			"num_predict": 64,
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Model         string `json:"model"`
		Response      string `json:"response"`
		Done          bool   `json:"done"`
		TotalDuration int64  `json:"total_duration"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.Model != "groq:openai/gpt-oss-20b" {
		t.Fatalf("expected response model override, got %q", result.Model)
	}
	if result.Response != "ok" || !result.Done || result.TotalDuration <= 0 {
		t.Fatalf("unexpected response: %#v", result)
	}
	if provider.model != "groq:openai/gpt-oss-20b" {
		t.Fatalf("expected provider model override, got %q", provider.model)
	}
	if provider.request.System != "answer briefly" {
		t.Fatalf("expected system to be forwarded, got %q", provider.request.System)
	}
	if provider.request.Temperature == nil || *provider.request.Temperature != 0.3 {
		t.Fatalf("expected temperature to be forwarded, got %#v", provider.request.Temperature)
	}
	if provider.request.MaxOutputTokens == nil || *provider.request.MaxOutputTokens != 64 {
		t.Fatalf("expected num_predict to be forwarded, got %#v", provider.request.MaxOutputTokens)
	}
	if len(provider.request.ResponseSchema) == 0 {
		t.Fatal("expected response schema to be forwarded")
	}
}

func TestOllamaGenerateRejectsStreaming(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"model":  "gemini:gemini-3.6-flash",
		"prompt": "hello",
		"stream": true,
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected status 400, got %d: %s", rec.Code, rec.Body.String())
	}
}

func TestOllamaGenerateJSONFormat(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"prompt": "hello",
		"format": "json",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if string(provider.request.ResponseSchema) != `{"type":"object"}` {
		t.Fatalf("unexpected JSON format schema: %s", provider.request.ResponseSchema)
	}
}

func TestChatCompletionsEndpoint(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"model": "groq:openai/gpt-oss-20b",
		"messages": []map[string]any{
			{"role": "system", "content": "answer briefly"},
			{"role": "user", "content": "hello"},
		},
		"temperature": 0.2,
		"max_tokens":  64,
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.Object != "chat.completion" || result.Model != "groq:openai/gpt-oss-20b" {
		t.Fatalf("unexpected completion response: %#v", result)
	}
	if len(result.Choices) != 1 || result.Choices[0].Message.Role != "assistant" || result.Choices[0].Message.Content != "ok" {
		t.Fatalf("unexpected choices: %#v", result.Choices)
	}
	if provider.model != "groq:openai/gpt-oss-20b" {
		t.Fatalf("expected provider model override, got %q", provider.model)
	}
	if len(provider.chatRequest.Messages) != 2 {
		t.Fatalf("expected messages to be forwarded, got %#v", provider.chatRequest.Messages)
	}
	if provider.chatRequest.Messages[0].Role != "system" || provider.chatRequest.Messages[1].Role != "user" {
		t.Fatalf("unexpected messages: %#v", provider.chatRequest.Messages)
	}
	if provider.chatRequest.Temperature == nil || *provider.chatRequest.Temperature != 0.2 {
		t.Fatalf("expected temperature to be forwarded, got %#v", provider.chatRequest.Temperature)
	}
	if provider.chatRequest.MaxOutputTokens == nil || *provider.chatRequest.MaxOutputTokens != 64 {
		t.Fatalf("expected max_tokens to be forwarded, got %#v", provider.chatRequest.MaxOutputTokens)
	}
}

func TestChatCompletionsEndpointAcceptsResponseFormat(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"messages": []map[string]any{
			{"role": "user", "content": "hello"},
		},
		"response_format": map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "response",
				"strict": true,
				"schema": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"answer": map[string]any{"type": "string"},
					},
					"required": []string{"answer"},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if len(provider.chatRequest.ResponseSchema) == 0 {
		t.Fatal("expected response schema to be forwarded")
	}
}

func TestChatCompletionsEndpointStreamsSingleChunk(t *testing.T) {
	service, err := application.NewAIService(fakeProvider{}, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"stream": true,
		"messages": []map[string]any{
			{"role": "user", "content": "hello"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.HasPrefix(rec.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected event stream content type, got %q", rec.Header().Get("Content-Type"))
	}
	if !strings.Contains(rec.Body.String(), "data: [DONE]") {
		t.Fatalf("expected stream done marker, got %s", rec.Body.String())
	}
}

func TestChatCompletionsEndpointUsesToolFallbacks(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"}, []string{"groq:openai/gpt-oss-120b"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"messages": []map[string]any{
			{"role": "user", "content": "hello"},
		},
		"tools": []map[string]any{
			{
				"type": "function",
				"function": map[string]any{
					"name":        "get_status",
					"description": "Get status",
					"parameters":  map[string]any{"type": "object"},
				},
			},
		},
		"tool_choice": "auto",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if provider.model != "groq:openai/gpt-oss-120b" {
		t.Fatalf("expected tool fallback model, got %q", provider.model)
	}
	if len(provider.chatRequest.Tools) == 0 {
		t.Fatal("expected tools to be forwarded")
	}
}

func TestChatCompletionsEndpointReturnsToolCalls(t *testing.T) {
	toolCalls := json.RawMessage(`[{"id":"call_1","type":"function","function":{"name":"get_status","arguments":"{}"}}]`)
	provider := &capturingProvider{
		chatResponse: domain.ChatResponse{
			Model: "gemini:gemini-3.6-flash",
			Message: domain.ChatMessage{
				Role:      "assistant",
				Content:   json.RawMessage("null"),
				ToolCalls: toolCalls,
			},
			FinishReason: "tool_calls",
		},
	}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"}, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"messages": []map[string]any{
			{"role": "user", "content": "hello"},
		},
		"tools": []map[string]any{
			{
				"type": "function",
				"function": map[string]any{
					"name":       "get_status",
					"parameters": map[string]any{"type": "object"},
				},
			},
		},
		"tool_choice": "required",
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var result struct {
		Choices []struct {
			Message struct {
				Content   any             `json:"content"`
				ToolCalls json.RawMessage `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Choices) != 1 || result.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("unexpected response: %#v", result)
	}
	if string(result.Choices[0].Message.ToolCalls) != string(toolCalls) {
		t.Fatalf("unexpected tool calls: %s", result.Choices[0].Message.ToolCalls)
	}
}

type fakeProvider struct{}

func (fakeProvider) Generate(_ context.Context, model string, _ domain.GenerateRequest) (domain.GenerateResponse, error) {
	return domain.GenerateResponse{Model: model, Text: "ok"}, nil
}

func (fakeProvider) Chat(_ context.Context, model string, _ domain.ChatRequest) (domain.ChatResponse, error) {
	return domain.ChatResponse{
		Model: model,
		Message: domain.ChatMessage{
			Role:    "assistant",
			Content: json.RawMessage(`"ok"`),
		},
		FinishReason: "stop",
	}, nil
}

type capturingProvider struct {
	model        string
	request      domain.GenerateRequest
	chatRequest  domain.ChatRequest
	chatResponse domain.ChatResponse
}

func (p *capturingProvider) Generate(_ context.Context, model string, req domain.GenerateRequest) (domain.GenerateResponse, error) {
	p.model = model
	p.request = req
	return domain.GenerateResponse{Model: model, Text: "ok"}, nil
}

func (p *capturingProvider) Chat(_ context.Context, model string, req domain.ChatRequest) (domain.ChatResponse, error) {
	p.model = model
	p.chatRequest = req
	if strings.TrimSpace(p.chatResponse.Model) != "" {
		return p.chatResponse, nil
	}
	return domain.ChatResponse{
		Model: model,
		Message: domain.ChatMessage{
			Role:    "assistant",
			Content: json.RawMessage(`"ok"`),
		},
		FinishReason: "stop",
	}, nil
}

func TestChatCompletionsEndpointStreamsIndexedToolCallsAndUsage(t *testing.T) {
	provider := &capturingProvider{
		chatResponse: domain.ChatResponse{
			Model: "gemini:gemini-3.6-flash",
			Message: domain.ChatMessage{
				Role:      "assistant",
				Content:   json.RawMessage("null"),
				ToolCalls: json.RawMessage(`[{"id":"call_1","type":"function","function":{"name":"get_status","arguments":"{}"}},{"id":"call_2","type":"function","function":{"name":"get_logs","arguments":"{}"}}]`),
			},
			FinishReason: "tool_calls",
			Usage:        domain.Usage{PromptTokens: 50, CompletionTokens: 12},
		},
	}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	body, err := json.Marshal(map[string]any{
		"model":    "gemini:gemini-3.6-flash",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "hello"}},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-key")
	rec := httptest.NewRecorder()

	server.ServeHTTP(rec, req)

	type chunk struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Index *int   `json:"index"`
					ID    string `json:"id"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	var chunks []chunk
	for _, line := range strings.Split(rec.Body.String(), "\n") {
		payload, ok := strings.CutPrefix(line, "data: ")
		if !ok || payload == "[DONE]" {
			continue
		}
		var parsed chunk
		if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, parsed)
	}
	if len(chunks) != 2 {
		t.Fatalf("expected 2 chunks, got %d: %s", len(chunks), rec.Body.String())
	}

	calls := chunks[0].Choices[0].Delta.ToolCalls
	if len(calls) != 2 {
		t.Fatalf("expected 2 tool calls, got %d", len(calls))
	}
	for i, call := range calls {
		if call.Index == nil || *call.Index != i {
			t.Fatalf("expected tool call %s to carry index %d", call.ID, i)
		}
	}

	usage := chunks[1].Usage
	if usage == nil || usage.PromptTokens != 50 || usage.CompletionTokens != 12 || usage.TotalTokens != 62 {
		t.Fatalf("expected usage on the final chunk, got %+v", usage)
	}
}

func TestChatCompletionsEndpointReasoningEffort(t *testing.T) {
	tests := []struct {
		name       string
		effort     any
		wantStatus int
		want       domain.ReasoningEffort
	}{
		{"absent", nil, http.StatusOK, ""},
		{"null", "null", http.StatusOK, ""},
		{"none", "none", http.StatusOK, domain.ReasoningEffortNone},
		{"low", "low", http.StatusOK, domain.ReasoningEffortLow},
		{"medium", "medium", http.StatusOK, domain.ReasoningEffortMedium},
		{"high", "high", http.StatusOK, domain.ReasoningEffortHigh},
		{"streamed", "medium", http.StatusOK, domain.ReasoningEffortMedium},
		{"unknown", "extreme", http.StatusBadRequest, ""},
		{"wrong case", "High", http.StatusBadRequest, ""},
		{"empty", "", http.StatusBadRequest, ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &capturingProvider{}
			service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
			if err != nil {
				t.Fatal(err)
			}
			server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

			payload := map[string]any{
				"messages": []map[string]any{{"role": "user", "content": "hello"}},
			}
			if tt.name == "streamed" {
				payload["stream"] = true
			}
			if tt.effort == "null" {
				payload["reasoning_effort"] = nil
			} else if tt.effort != nil {
				payload["reasoning_effort"] = tt.effort
			}
			body, err := json.Marshal(payload)
			if err != nil {
				t.Fatal(err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			req.Header.Set("Authorization", "Bearer test-key")
			rec := httptest.NewRecorder()

			server.ServeHTTP(rec, req)

			if rec.Code != tt.wantStatus {
				t.Fatalf("expected status %d, got %d: %s", tt.wantStatus, rec.Code, rec.Body.String())
			}
			if tt.wantStatus == http.StatusBadRequest {
				if !strings.Contains(rec.Body.String(), "reasoning_effort must be one of none, low, medium, high") {
					t.Fatalf("expected a reasoning_effort error, got %s", rec.Body.String())
				}
				if provider.model != "" {
					t.Fatalf("expected no provider call, got one to %q", provider.model)
				}
				return
			}
			if provider.chatRequest.ReasoningEffort != tt.want {
				t.Fatalf("expected reasoning effort %q, got %q", tt.want, provider.chatRequest.ReasoningEffort)
			}
		})
	}
}

type recordingExecutor struct{ listed int }

func (e *recordingExecutor) ListTools(context.Context) ([]domain.ToolDefinition, error) {
	e.listed++
	return []domain.ToolDefinition{{Name: "kube__get_pods"}}, nil
}

func (e *recordingExecutor) ExecuteTool(context.Context, string, string, string) (domain.ToolResult, error) {
	return domain.ToolResult{}, nil
}

func TestChatCompletionsEndpointHonoursClientManagedTools(t *testing.T) {
	provider := &capturingProvider{}
	service, err := application.NewAIService(provider, []string{"gemini:gemini-3.6-flash"})
	if err != nil {
		t.Fatal(err)
	}
	executor := &recordingExecutor{}
	service.SetToolExecutor(executor, 4)
	server := NewServer(service, slog.New(slog.DiscardHandler), []string{"test-key"}).Routes()

	capabilities := httptest.NewRequest(http.MethodGet, "/v1/capabilities", nil)
	rec := httptest.NewRecorder()
	server.ServeHTTP(rec, capabilities)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected capabilities to require auth, got %d", rec.Code)
	}
	capabilities.Header.Set("Authorization", "Bearer test-key")
	rec = httptest.NewRecorder()
	server.ServeHTTP(rec, capabilities)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"client_managed_tools":true`) {
		t.Fatalf("unexpected capabilities: %d %s", rec.Code, rec.Body.String())
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"mcp_enabled":false,"messages":[{"role":"user","content":"hello"}]}`))
	req.Header.Set("Authorization", "Bearer test-key")
	rec = httptest.NewRecorder()
	server.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if executor.listed != 0 || len(provider.chatRequest.Tools) != 0 {
		t.Fatal("gateway tools were exposed to a client-managed request")
	}
}
