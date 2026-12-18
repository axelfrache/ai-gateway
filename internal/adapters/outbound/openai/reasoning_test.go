package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/frachea/ai-gateway/internal/domain"
)

func TestClientChatForwardsReasoningEffortOnlyWhereAccepted(t *testing.T) {
	groq := func() *Client {
		return NewClient("Groq", "test-key", "https://groq.test", "max_completion_tokens", time.Second)
	}
	mistral := func() *Client {
		return NewClient("Mistral", "test-key", "https://mistral.test", "max_tokens", time.Second)
	}
	openRouter := func() *Client {
		return NewOpenRouterClient("test-key", "https://openrouter.test", time.Second)
	}
	schema := json.RawMessage(`{"type":"object"}`)

	tests := []struct {
		name   string
		client func() *Client
		model  string
		effort domain.ReasoningEffort
		schema json.RawMessage
		// Value sent, "" when the field is left out.
		want string
	}{
		{"absent effort", groq, "openai/gpt-oss-120b", "", nil, ""},
		{"groq gpt-oss none falls back to low", groq, "openai/gpt-oss-120b", "none", nil, "low"},
		{"groq gpt-oss low", groq, "openai/gpt-oss-20b", "low", nil, "low"},
		{"groq gpt-oss medium", groq, "openai/gpt-oss-20b", "medium", nil, "medium"},
		{"groq gpt-oss high", groq, "openai/gpt-oss-120b", "high", nil, "high"},
		{"groq qwen none", groq, "qwen/qwen3.8-27b", "none", nil, "none"},
		{"groq non-reasoning model", groq, "llama-3.3-70b-versatile", "high", nil, ""},

		{"mistral alias is not trusted", mistral, "mistral-small-latest", "high", nil, ""},
		{"mistral ministral", mistral, "ministral-8b-latest", "low", nil, ""},
		{"mistral small 4 none", mistral, "mistral-small-2603", "none", nil, "none"},
		{"mistral small 4 low turns reasoning on", mistral, "mistral-small-2603", "low", nil, "high"},
		{"mistral medium 3.5 medium", mistral, "mistral-medium-3-5", "medium", nil, "high"},
		{"mistral large 4 none falls back to low", mistral, "mistral-large-4-0", "none", nil, "low"},
		{"mistral large 4 medium", mistral, "mistral-large-4-0", "medium", nil, "medium"},
		{"mistral small 4 high", mistral, "mistral-small-2603", "high", nil, "high"},
		{"mistral medium 3.5 none", mistral, "mistral-medium-3-5", "none", nil, "none"},
		{"mistral medium alias is not trusted", mistral, "mistral-medium-latest", "high", nil, ""},
		{"mistral medium dated id is not documented for reasoning", mistral, "mistral-medium-2604", "high", nil, ""},
		{"mistral large 3 does not reason", mistral, "mistral-large-2512", "low", nil, ""},

		{"openrouter forwards", openRouter, "openrouter/free", "medium", nil, "medium"},
		{"openrouter forwards none", openRouter, "openai/gpt-oss-20b:free", "none", nil, "none"},
		{"openrouter drops it under require_parameters", openRouter, "openrouter/free", "high", schema, ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var payload map[string]any
			client := tt.client()
			client.httpClient = &http.Client{
				Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
						t.Fatal(err)
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{"application/json"}},
						Body:       ioNopCloser{strings.NewReader(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)},
					}, nil
				}),
			}

			_, err := client.Chat(context.Background(), tt.model, domain.ChatRequest{
				Messages:        []domain.ChatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
				ResponseSchema:  tt.schema,
				ReasoningEffort: tt.effort,
			})
			if err != nil {
				t.Fatal(err)
			}

			got, present := payload["reasoning_effort"]
			if tt.want == "" {
				if present {
					t.Fatalf("expected no reasoning_effort, got %#v", got)
				}
				return
			}
			if got != tt.want {
				t.Fatalf("expected reasoning_effort %q, got %#v", tt.want, got)
			}
		})
	}
}
