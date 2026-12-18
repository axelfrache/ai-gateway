package httpapi

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/frachea/ai-gateway/internal/application"
	"github.com/frachea/ai-gateway/internal/domain"
)

type Server struct {
	service *application.AIService
	logger  *slog.Logger
	apiKeys []string
}

func NewServer(service *application.AIService, logger *slog.Logger, apiKeys []string) *Server {
	return &Server{
		service: service,
		logger:  logger,
		apiKeys: compactStrings(apiKeys),
	}
}

func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /", s.dashboard)
	mux.HandleFunc("GET /healthz", s.health)
	mux.Handle("GET /api/tags", s.requireAuth(http.HandlerFunc(s.ollamaTags)))
	mux.Handle("GET /api/tags/available", s.requireAuth(http.HandlerFunc(s.ollamaTags)))
	mux.Handle("POST /api/generate", s.requireAuth(http.HandlerFunc(s.ollamaGenerate)))
	mux.Handle("GET /v1/capabilities", s.requireAuth(http.HandlerFunc(s.capabilities)))
	mux.Handle("GET /v1/models", s.requireAuth(http.HandlerFunc(s.models)))
	mux.Handle("GET /v1/models/available", s.requireAuth(http.HandlerFunc(s.models)))
	mux.Handle("POST /v1/models/check", s.requireAuth(http.HandlerFunc(s.checkModels)))
	mux.Handle("POST /v1/generate", s.requireAuth(http.HandlerFunc(s.generate)))
	mux.Handle("POST /v1/chat/completions", s.requireAuth(http.HandlerFunc(s.chatCompletions)))
	return requestLogger(s.logger, mux)
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) capabilities(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]bool{"client_managed_tools": true})
}

func (s *Server) dashboard(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}

	models := s.service.Models()

	html := `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>AI Gateway Status</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 40px auto; max-width: 800px; line-height: 1.6; color: #333; }
  table { width: 100%; border-collapse: collapse; margin-top: 20px; }
  th, td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
  th { background: #f5f5f5; }
  .badge { padding: 4px 8px; border-radius: 12px; font-size: 12px; font-weight: bold; }
  .badge.ok { background: #e6f4ea; color: #1e8e3e; }
  .badge.err { background: #fce8e6; color: #d93025; }
  .alias { font-style: italic; color: #666; }
</style>
</head>
<body>
  <h1>AI Gateway Status</h1>
  <p>Live fallback chain and availability status.</p>
  <table>
    <thead>
      <tr>
        <th>Candidate / Alias</th>
        <th>Provider</th>
        <th>Status</th>
      </tr>
    </thead>
    <tbody>
`
	for _, m := range models {
		status := "<span class=\"badge err\">Unavailable (Cooldown)</span>"
		if m.Available {
			status = "<span class=\"badge ok\">Available</span>"
		}

		nameClass := ""
		if m.Provider == "ai-gateway" {
			nameClass = "class=\"alias\""
		}

		html += fmt.Sprintf("<tr><td %s>%s</td><td>%s</td><td>%s</td></tr>", nameClass, m.Name, m.Provider, status)
	}

	html += `
    </tbody>
  </table>
</body>
</html>`

	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	w.Write([]byte(html))
}

func (s *Server) generate(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var payload generateRequest
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body", nil)
		return
	}

	result, err := s.service.Generate(r.Context(), domain.GenerateRequest{
		Prompt:          payload.Prompt,
		System:          payload.System,
		Model:           payload.Model,
		Models:          payload.Models,
		Temperature:     payload.Temperature,
		MaxOutputTokens: payload.MaxOutputTokens,
		ResponseSchema:  payload.ResponseSchema,
	})
	s.logAttempts(r, result.Attempts)
	if err != nil {
		statusCode := statusCodeFor(err)
		writeError(w, statusCode, err.Error(), result.Attempts)
		return
	}

	writeJSON(w, http.StatusOK, result)
}

func (s *Server) models(w http.ResponseWriter, r *http.Request) {
	availableOnly := r.URL.Query().Get("available") == "true" || r.URL.Path == "/v1/models/available"
	var models []domain.ModelInfo
	if availableOnly {
		models = s.service.AvailableModels()
	} else {
		models = s.service.Models()
	}
	data := make([]openAIModel, 0, len(models))
	for _, model := range models {
		owner := model.Provider
		if owner == "" {
			owner = "ai-gateway"
		}
		data = append(data, openAIModel{
			ID:      model.Name,
			Object:  "model",
			Created: 0,
			OwnedBy: owner,
		})
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
		"models": models,
	})
}

func (s *Server) checkModels(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var payload checkModelsRequest
	if r.Body != nil {
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil && !errors.Is(err, io.EOF) {
			writeError(w, http.StatusBadRequest, "invalid JSON body", nil)
			return
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"models": s.service.CheckModels(r.Context(), payload.Models),
	})
}

func (s *Server) ollamaTags(w http.ResponseWriter, r *http.Request) {
	availableOnly := r.URL.Query().Get("available") == "true" || r.URL.Path == "/api/tags/available"
	var models []domain.ModelInfo
	if availableOnly {
		models = s.service.AvailableModels()
	} else {
		models = s.service.Models()
	}
	items := make([]ollamaModel, 0, len(models))
	modifiedAt := time.Now().UTC()

	for _, model := range models {
		family := model.Provider
		if family == "" {
			family = "unknown"
		}

		items = append(items, ollamaModel{
			Name:       model.Name,
			Model:      model.Name,
			ModifiedAt: modifiedAt,
			Details: ollamaModelDetails{
				Format: "remote",
				Family: family,
				Families: []string{
					family,
				},
				ParameterSize:     "",
				QuantizationLevel: "",
			},
		})
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"models": items,
	})
}

func (s *Server) ollamaGenerate(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var payload ollamaGenerateRequest
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body", nil)
		return
	}

	if payload.Stream != nil && *payload.Stream {
		writeError(w, http.StatusBadRequest, "streaming is not supported", nil)
		return
	}

	responseSchema, err := ollamaFormatToSchema(payload.Format)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error(), nil)
		return
	}

	start := time.Now()
	result, err := s.service.Generate(r.Context(), domain.GenerateRequest{
		Prompt:          payload.Prompt,
		System:          payload.System,
		Model:           payload.Model,
		Models:          payload.Models,
		Temperature:     payload.Options.Temperature,
		MaxOutputTokens: payload.Options.NumPredict,
		ResponseSchema:  responseSchema,
	})
	s.logAttempts(r, result.Attempts)
	if err != nil {
		statusCode := statusCodeFor(err)
		writeError(w, statusCode, err.Error(), result.Attempts)
		return
	}

	writeJSON(w, http.StatusOK, ollamaGenerateResponse{
		Model:         result.Model,
		CreatedAt:     time.Now().UTC(),
		Response:      result.Text,
		Done:          true,
		DoneReason:    "stop",
		TotalDuration: time.Since(start).Nanoseconds(),
	})
}

func (s *Server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var payload chatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body", nil)
		return
	}

	responseSchema, err := openAIResponseFormatToSchema(payload.ResponseFormat)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error(), nil)
		return
	}

	maxOutputTokens := payload.MaxTokens
	if maxOutputTokens == nil {
		maxOutputTokens = payload.MaxCompletionTokens
	}

	var reasoningEffort domain.ReasoningEffort
	if payload.ReasoningEffort != nil {
		reasoningEffort = domain.ReasoningEffort(*payload.ReasoningEffort)
		if !reasoningEffort.Valid() {
			writeError(w, http.StatusBadRequest, domain.InvalidReasoningEffort(*payload.ReasoningEffort).Error(), nil)
			return
		}
	}

	result, err := s.service.Chat(r.Context(), domain.ChatRequest{
		Messages:        domainMessages(payload.Messages),
		Model:           payload.Model,
		Models:          payload.Models,
		Temperature:     payload.Temperature,
		MaxOutputTokens: maxOutputTokens,
		ResponseSchema:  responseSchema,
		Tools:           payload.Tools,
		ToolChoice:      payload.ToolChoice,
		ReasoningEffort: reasoningEffort,

		DisableServerTools: payload.MCPEnabled != nil && !*payload.MCPEnabled,
	})
	s.logAttempts(r, result.Attempts)
	if err != nil {
		statusCode := statusCodeFor(err)
		writeError(w, statusCode, err.Error(), result.Attempts)
		return
	}

	if payload.Stream {
		writeChatCompletionStream(w, result)
		return
	}

	writeJSON(w, http.StatusOK, newChatCompletionResponse(result))
}

type generateRequest struct {
	Prompt          string          `json:"prompt"`
	System          string          `json:"system,omitempty"`
	Model           string          `json:"model,omitempty"`
	Models          []string        `json:"models,omitempty"`
	Temperature     *float64        `json:"temperature,omitempty"`
	MaxOutputTokens *int            `json:"max_output_tokens,omitempty"`
	ResponseSchema  json.RawMessage `json:"response_schema,omitempty"`
}

type checkModelsRequest struct {
	Models []string `json:"models,omitempty"`
}

type openAIModel struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type chatCompletionRequest struct {
	Model               string          `json:"model,omitempty"`
	Models              []string        `json:"models,omitempty"`
	Messages            []chatMessage   `json:"messages"`
	Temperature         *float64        `json:"temperature,omitempty"`
	MaxTokens           *int            `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int            `json:"max_completion_tokens,omitempty"`
	Stream              bool            `json:"stream,omitempty"`
	ResponseFormat      json.RawMessage `json:"response_format,omitempty"`
	Tools               json.RawMessage `json:"tools,omitempty"`
	ToolChoice          json.RawMessage `json:"tool_choice,omitempty"`
	ReasoningEffort     *string         `json:"reasoning_effort,omitempty"`
	MCPEnabled          *bool           `json:"mcp_enabled,omitempty"`
}

type chatMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
}

type chatCompletionResponse struct {
	ID           string                 `json:"id"`
	Object       string                 `json:"object"`
	Created      int64                  `json:"created"`
	Model        string                 `json:"model"`
	Choices      []chatCompletionChoice `json:"choices"`
	Usage        chatCompletionUsage    `json:"usage"`
	FallbackUsed bool                   `json:"fallback_used"`
}

type chatCompletionChoice struct {
	Index        int                    `json:"index"`
	Message      *chatCompletionMessage `json:"message,omitempty"`
	Delta        *chatCompletionDelta   `json:"delta,omitempty"`
	FinishReason *string                `json:"finish_reason"`
}

type chatCompletionMessage struct {
	Role      string          `json:"role"`
	Content   any             `json:"content"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
}

type chatCompletionDelta struct {
	Role      string          `json:"role,omitempty"`
	Content   any             `json:"content,omitempty"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
}

type chatCompletionUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type ollamaGenerateRequest struct {
	Model   string          `json:"model,omitempty"`
	Models  []string        `json:"models,omitempty"`
	Prompt  string          `json:"prompt"`
	System  string          `json:"system,omitempty"`
	Stream  *bool           `json:"stream,omitempty"`
	Format  json.RawMessage `json:"format,omitempty"`
	Options ollamaOptions   `json:"options,omitempty"`
}

type ollamaOptions struct {
	Temperature *float64 `json:"temperature,omitempty"`
	NumPredict  *int     `json:"num_predict,omitempty"`
}

type ollamaGenerateResponse struct {
	Model         string    `json:"model"`
	CreatedAt     time.Time `json:"created_at"`
	Response      string    `json:"response"`
	Done          bool      `json:"done"`
	DoneReason    string    `json:"done_reason,omitempty"`
	TotalDuration int64     `json:"total_duration"`
}

type ollamaModel struct {
	Name       string             `json:"name"`
	Model      string             `json:"model"`
	ModifiedAt time.Time          `json:"modified_at"`
	Size       int64              `json:"size"`
	Digest     string             `json:"digest"`
	Details    ollamaModelDetails `json:"details"`
}

type ollamaModelDetails struct {
	Format            string   `json:"format"`
	Family            string   `json:"family"`
	Families          []string `json:"families"`
	ParameterSize     string   `json:"parameter_size"`
	QuantizationLevel string   `json:"quantization_level"`
}

func ollamaFormatToSchema(format json.RawMessage) (json.RawMessage, error) {
	if len(format) == 0 {
		return nil, nil
	}

	var value any
	if err := json.Unmarshal(format, &value); err != nil {
		return nil, errors.New("format must be json or a JSON schema object")
	}

	switch typed := value.(type) {
	case string:
		if typed != "json" {
			return nil, errors.New("format must be json or a JSON schema object")
		}
		return json.RawMessage(`{"type":"object"}`), nil
	case map[string]any:
		if len(typed) == 0 {
			return nil, errors.New("format must be json or a JSON schema object")
		}
		return format, nil
	default:
		return nil, errors.New("format must be json or a JSON schema object")
	}
}

func openAIResponseFormatToSchema(format json.RawMessage) (json.RawMessage, error) {
	if len(format) == 0 {
		return nil, nil
	}

	var value map[string]json.RawMessage
	if err := json.Unmarshal(format, &value); err != nil {
		return nil, errors.New("response_format must be a JSON object")
	}

	var formatType string
	if rawJSONHasValue(value["type"]) {
		if err := json.Unmarshal(value["type"], &formatType); err != nil {
			return nil, errors.New("response_format.type must be a string")
		}
	}

	switch formatType {
	case "", "text":
		return nil, nil
	case "json_object":
		return json.RawMessage(`{"type":"object"}`), nil
	case "json_schema":
		var jsonSchema struct {
			Schema json.RawMessage `json:"schema"`
		}
		if err := json.Unmarshal(value["json_schema"], &jsonSchema); err != nil || len(jsonSchema.Schema) == 0 {
			return nil, errors.New("response_format.json_schema.schema is required")
		}
		return jsonSchema.Schema, nil
	default:
		return nil, errors.New("unsupported response_format.type")
	}
}

func domainMessages(messages []chatMessage) []domain.ChatMessage {
	result := make([]domain.ChatMessage, 0, len(messages))
	for _, message := range messages {
		result = append(result, domain.ChatMessage{
			Role:       message.Role,
			Content:    message.Content,
			ToolCallID: message.ToolCallID,
			Name:       message.Name,
			ToolCalls:  message.ToolCalls,
		})
	}
	return result
}

func chatMessageContentValue(raw json.RawMessage) any {
	if !rawJSONHasValue(raw) {
		return nil
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return nil
	}
	return value
}

func newChatCompletionResponse(result domain.ChatResult) chatCompletionResponse {
	reason := strings.TrimSpace(result.FinishReason)
	if reason == "" {
		reason = "stop"
	}
	content := chatMessageContentValue(result.Message.Content)
	return chatCompletionResponse{
		ID:      chatCompletionID(),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   result.Model,
		Choices: []chatCompletionChoice{
			{
				Index: 0,
				Message: &chatCompletionMessage{
					Role:      "assistant",
					Content:   content,
					ToolCalls: result.Message.ToolCalls,
				},
				FinishReason: &reason,
			},
		},
		Usage:        newChatCompletionUsage(result.Usage),
		FallbackUsed: result.FallbackUsed,
	}
}

// logAttempts records which models a request tried and how long each took, to
// tell a slow model from a long fallback chain. Prompts are never logged.
func (s *Server) logAttempts(r *http.Request, attempts []domain.Attempt) {
	for i, attempt := range attempts {
		s.logger.InfoContext(r.Context(), "model attempt",
			"path", r.URL.Path,
			"attempt", i+1,
			"model", attempt.Model,
			"status", attempt.Status,
			"latency_ms", attempt.LatencyMillis,
			"error", attempt.Error,
		)
	}
}

func newChatCompletionUsage(usage domain.Usage) chatCompletionUsage {
	return chatCompletionUsage{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.PromptTokens + usage.CompletionTokens,
	}
}

// indexedToolCalls adds the per-call index that OpenAI streaming clients
// use to tell parallel calls apart; without it they merge every call into
// the first one.
func indexedToolCalls(raw json.RawMessage) json.RawMessage {
	if !rawJSONHasValue(raw) {
		return raw
	}
	var calls []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &calls); err != nil {
		return raw
	}
	for i := range calls {
		calls[i]["index"] = json.RawMessage(strconv.Itoa(i))
	}
	indexed, err := json.Marshal(calls)
	if err != nil {
		return raw
	}
	return indexed
}

func writeChatCompletionStream(w http.ResponseWriter, result domain.ChatResult) {
	id := chatCompletionID()
	created := time.Now().Unix()
	reason := strings.TrimSpace(result.FinishReason)
	if reason == "" {
		reason = "stop"
	}
	content := chatMessageContentValue(result.Message.Content)

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	writeSSE(w, map[string]any{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   result.Model,
		"choices": []chatCompletionChoice{
			{
				Index: 0,
				Delta: &chatCompletionDelta{
					Role:      "assistant",
					Content:   content,
					ToolCalls: indexedToolCalls(result.Message.ToolCalls),
				},
				FinishReason: nil,
			},
		},
	})
	writeSSE(w, map[string]any{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   result.Model,
		"choices": []chatCompletionChoice{
			{
				Index:        0,
				Delta:        &chatCompletionDelta{},
				FinishReason: &reason,
			},
		},
		"usage": newChatCompletionUsage(result.Usage),
	})
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

func writeSSE(w http.ResponseWriter, value any) {
	body, err := json.Marshal(value)
	if err != nil {
		return
	}
	_, _ = fmt.Fprintf(w, "data: %s\n\n", body)
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

func chatCompletionID() string {
	return fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
}

func rawJSONHasValue(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	return trimmed != "" && trimmed != "null"
}

func statusCodeFor(err error) int {
	var aiErr *domain.AIError
	if !errors.As(err, &aiErr) {
		return http.StatusInternalServerError
	}

	switch aiErr.Kind {
	case domain.ErrorKindInvalidRequest:
		return http.StatusBadRequest
	case domain.ErrorKindAuth:
		return http.StatusBadGateway
	case domain.ErrorKindRateLimited, domain.ErrorKindTemporary, domain.ErrorKindModelUnavailable, domain.ErrorKindNoModel:
		return http.StatusServiceUnavailable
	case domain.ErrorKindSafety:
		return http.StatusUnprocessableEntity
	default:
		return http.StatusInternalServerError
	}
}

func writeJSON(w http.ResponseWriter, statusCode int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	_ = json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, statusCode int, message string, attempts []domain.Attempt) {
	writeJSON(w, statusCode, map[string]any{
		"error":    message,
		"attempts": attempts,
	})
}

func (s *Server) requireAuth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.authorized(r) {
			next.ServeHTTP(w, r)
			return
		}

		w.Header().Set("WWW-Authenticate", "Bearer")
		writeError(w, http.StatusUnauthorized, "unauthorized", nil)
	})
}

func (s *Server) authorized(r *http.Request) bool {
	token := bearerToken(r.Header.Get("Authorization"))
	if token == "" {
		token = strings.TrimSpace(r.Header.Get("X-API-Key"))
	}
	if token == "" {
		return false
	}

	for _, apiKey := range s.apiKeys {
		if subtle.ConstantTimeCompare([]byte(token), []byte(apiKey)) == 1 {
			return true
		}
	}
	return false
}

func bearerToken(value string) string {
	const prefix = "Bearer "
	if !strings.HasPrefix(value, prefix) {
		return ""
	}
	return strings.TrimSpace(strings.TrimPrefix(value, prefix))
}

func compactStrings(values []string) []string {
	compacted := make([]string, 0, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value != "" {
			compacted = append(compacted, value)
		}
	}
	return compacted
}

func requestLogger(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		next.ServeHTTP(w, r)
		logger.InfoContext(context.Background(), "http request",
			"method", r.Method,
			"path", r.URL.Path,
			"duration_ms", time.Since(start).Milliseconds(),
		)
	})
}
