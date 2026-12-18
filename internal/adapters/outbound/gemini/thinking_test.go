package gemini

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/frachea/ai-gateway/internal/domain"
)

func TestClientChatMapsReasoningEffortToThinkingConfig(t *testing.T) {
	limit := func(n int) *int { return &n }

	tests := []struct {
		name      string
		model     string
		effort    domain.ReasoningEffort
		maxTokens *int
		// Generation config sent, "" when there is none.
		want string
	}{
		{"absent effort sends no config", "gemini-3.6-flash", "", nil, ``},
		{"absent effort keeps max tokens alone", "gemini-3.6-flash", "", limit(64), `{"maxOutputTokens":64}`},

		{"gemini 3 flash none", "gemini-3.6-flash", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemini 3 flash low", "gemini-3.6-flash", "low", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 3 flash medium", "gemini-3.6-flash", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"medium"}}`},
		{"gemini 3 flash high", "gemini-3.6-flash", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemini 3 flash-lite none", "gemini-3.1-flash-lite", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemini 3.8 flash has no minimal", "gemini-3.8-flash", "none", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 3 pro has no minimal", "gemini-3.1-pro-preview", "none", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 3 pro preview has no medium", "gemini-3-pro-preview", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemini 4 has no minimal", "gemini-4-neon", "none", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 3.5 flash-lite none", "gemini-3.5-flash-lite", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemini 3.5 flash-lite high", "gemini-3.5-flash-lite", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemini 3.1 flash-lite medium", "gemini-3.1-flash-lite", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"medium"}}`},
		{"gemini 3 flash preview none", "gemini-3-flash-preview", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemini 3 flash preview medium", "gemini-3-flash-preview", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"medium"}}`},
		{"gemini 3.8 flash medium", "gemini-3.8-flash", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"medium"}}`},
		{"gemini 3.8 flash high", "gemini-3.8-flash", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemini 4 hydrogen none", "gemini-4-hydrogen", "none", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 4 hydrogen medium", "gemini-4-hydrogen", "medium", nil, `{"thinkingConfig":{"thinkingLevel":"medium"}}`},
		{"gemini 4 hydrogen high", "gemini-4-hydrogen", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemini 4 carbon low", "gemini-4-carbon", "low", nil, `{"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"gemini 4 model prefix", "models/gemini-4-neon", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemma 4 31b high", "gemma-4-31b-it", "high", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemma 4 26b none", "gemma-4-26b-a4b-it", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemini 3.5 flash is not in the thinking table", "gemini-3.5-flash", "high", nil, ``},
		{"gemini 3.7 flash is not in the thinking table", "gemini-3.7-flash", "none", nil, ``},
		{"level capped to fit half the output limit", "gemini-3.6-flash", "high", limit(4096), `{"maxOutputTokens":4096,"thinkingConfig":{"thinkingLevel":"low"}}`},
		{"level dropped to lowest under a small limit", "gemini-3.6-flash", "high", limit(1000), `{"maxOutputTokens":1000,"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"level kept under a large limit", "gemini-3.6-flash", "high", limit(65536), `{"maxOutputTokens":65536,"thinkingConfig":{"thinkingLevel":"high"}}`},

		{"gemma 4 none", "gemma-4-31b-it", "none", nil, `{"thinkingConfig":{"thinkingLevel":"minimal"}}`},
		{"gemma 4 low turns thinking on", "gemma-4-26b-a4b-it", "low", nil, `{"thinkingConfig":{"thinkingLevel":"high"}}`},
		{"gemma 4 off under a small limit", "gemma-4-31b-it", "high", limit(256), `{"maxOutputTokens":256,"thinkingConfig":{"thinkingLevel":"minimal"}}`},

		{"gemini 2.5 flash none", "gemini-2.5-flash", "none", nil, `{"thinkingConfig":{"thinkingBudget":0}}`},
		{"gemini 2.5 flash low", "gemini-2.5-flash", "low", nil, `{"thinkingConfig":{"thinkingBudget":1024}}`},
		{"gemini 2.5 flash high", "gemini-2.5-flash", "high", nil, `{"thinkingConfig":{"thinkingBudget":24576}}`},
		{"gemini 2.5 budget bounded to half the limit", "gemini-2.5-flash", "medium", limit(4000), `{"maxOutputTokens":4000,"thinkingConfig":{"thinkingBudget":2000}}`},
		{"gemini 2.5 pro cannot disable", "gemini-2.5-pro", "none", nil, `{"thinkingConfig":{"thinkingBudget":128}}`},
		{"gemini 2.5 flash-lite off below its minimum", "gemini-2.5-flash-lite", "low", limit(800), `{"maxOutputTokens":800,"thinkingConfig":{"thinkingBudget":0}}`},

		{"gemini 2.0 has no thinking control", "gemini-2.0-flash", "high", nil, ``},
		{"gemma 3 has no thinking control", "gemma-3-27b-it", "high", nil, ``},
		{"unversioned alias is left alone", "gemini-flash-latest", "high", nil, ``},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var payload struct {
				GenerationConfig json.RawMessage `json:"generationConfig"`
			}
			client := NewClient("test-key", "https://gemini.test", time.Second)
			client.httpClient = &http.Client{
				Transport: geminiRoundTrip(func(r *http.Request) (*http.Response, error) {
					if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
						t.Fatal(err)
					}
					return geminiResponse(http.StatusOK, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), nil
				}),
			}

			_, err := client.Chat(context.Background(), tt.model, domain.ChatRequest{
				Messages:        []domain.ChatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
				MaxOutputTokens: tt.maxTokens,
				ReasoningEffort: tt.effort,
			})
			if err != nil {
				t.Fatal(err)
			}
			if got := string(payload.GenerationConfig); got != tt.want {
				t.Fatalf("expected generationConfig %s, got %s", tt.want, got)
			}
		})
	}
}

func TestClientChatRetriesWithoutThinkingConfigWhenModelRejectsIt(t *testing.T) {
	var bodies []string
	client := NewClient("test-key", "https://gemini.test", time.Second)
	client.httpClient = &http.Client{
		Transport: geminiRoundTrip(func(r *http.Request) (*http.Response, error) {
			raw, _ := io.ReadAll(r.Body)
			bodies = append(bodies, string(raw))
			if strings.Contains(string(raw), "thinkingConfig") {
				return geminiResponse(http.StatusBadRequest, `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Thinking level is not supported for this model."}}`), nil
			}
			return geminiResponse(http.StatusOK, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), nil
		}),
	}

	response, err := client.Chat(context.Background(), "gemini-3.6-flash-image", domain.ChatRequest{
		Messages:        []domain.ChatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
		ReasoningEffort: domain.ReasoningEffortLow,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(bodies) != 2 {
		t.Fatalf("expected one retry, got %d requests", len(bodies))
	}
	if strings.Contains(bodies[1], "thinkingConfig") {
		t.Fatalf("expected the retry to drop thinkingConfig, got %s", bodies[1])
	}
	if string(response.Message.Content) != `"ok"` {
		t.Fatalf("unexpected response: %#v", response)
	}
}

func TestClientChatDoesNotRetryUnrelatedBadRequest(t *testing.T) {
	requests := 0
	client := NewClient("test-key", "https://gemini.test", time.Second)
	client.httpClient = &http.Client{
		Transport: geminiRoundTrip(func(r *http.Request) (*http.Response, error) {
			requests++
			return geminiResponse(http.StatusBadRequest, `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Invalid value at contents"}}`), nil
		}),
	}

	_, err := client.Chat(context.Background(), "gemini-3.6-flash", domain.ChatRequest{
		Messages:        []domain.ChatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
		ReasoningEffort: domain.ReasoningEffortHigh,
	})
	if domain.Kind(err) != domain.ErrorKindInvalidRequest {
		t.Fatalf("expected invalid request error, got %v", err)
	}
	if requests != 1 {
		t.Fatalf("expected no retry, got %d requests", requests)
	}
}

func TestClientChatReportsThinkingThatExhaustedTheOutputLimit(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			"thinking used the whole limit",
			`{"candidates":[{"content":{"parts":[]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"promptTokenCount":10,"thoughtsTokenCount":256}}`,
			"Gemini returned no message: thinking used 256 tokens and exhausted the output limit (finish reason MAX_TOKENS)",
		},
		{
			"no thinking involved",
			`{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}`,
			"Gemini returned no message",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := NewClient("test-key", "https://gemini.test", time.Second)
			client.httpClient = &http.Client{
				Transport: geminiRoundTrip(func(r *http.Request) (*http.Response, error) {
					return geminiResponse(http.StatusOK, tt.body), nil
				}),
			}

			_, err := client.Chat(context.Background(), "gemini-3.6-flash", domain.ChatRequest{
				Messages: []domain.ChatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
			})
			if err == nil || err.Error() != tt.want {
				t.Fatalf("expected error %q, got %v", tt.want, err)
			}
			if !domain.Retryable(err) {
				t.Fatalf("expected the error to stay retryable, got %q", domain.Kind(err))
			}
		})
	}
}
