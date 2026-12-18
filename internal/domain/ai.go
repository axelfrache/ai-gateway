package domain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
)

type GenerateRequest struct {
	Prompt          string
	System          string
	Model           string
	Models          []string
	Temperature     *float64
	MaxOutputTokens *int
	ResponseSchema  json.RawMessage
}

type GenerateResponse struct {
	Model string
	Text  string
}

type ChatRequest struct {
	Messages        []ChatMessage
	Model           string
	Models          []string
	Temperature     *float64
	MaxOutputTokens *int
	ResponseSchema  json.RawMessage
	Tools           json.RawMessage
	ToolChoice      json.RawMessage
	// Empty leaves each provider on its own default.
	ReasoningEffort ReasoningEffort
	// DisableServerTools keeps the gateway's own MCP tools out of the request,
	// for clients that declare and execute their tools themselves.
	DisableServerTools bool
}

type ReasoningEffort string

const (
	ReasoningEffortNone   ReasoningEffort = "none"
	ReasoningEffortLow    ReasoningEffort = "low"
	ReasoningEffortMedium ReasoningEffort = "medium"
	ReasoningEffortHigh   ReasoningEffort = "high"
)

func (e ReasoningEffort) Valid() bool {
	switch e {
	case ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh:
		return true
	}
	return false
}

func InvalidReasoningEffort(value string) *AIError {
	return NewError(ErrorKindInvalidRequest, 0, fmt.Sprintf("reasoning_effort must be one of none, low, medium, high (got %q)", value), nil)
}

type ChatMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
}

type ChatResponse struct {
	Model        string
	Message      ChatMessage
	FinishReason string
	Usage        Usage
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

func (u Usage) Add(other Usage) Usage {
	return Usage{
		PromptTokens:     u.PromptTokens + other.PromptTokens,
		CompletionTokens: u.CompletionTokens + other.CompletionTokens,
	}
}

type ToolDefinition struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

type ToolResult struct {
	ToolCallID string
	Name       string
	Content    string
	IsError    bool
}

type Attempt struct {
	Model         string `json:"model"`
	Status        string `json:"status"`
	Error         string `json:"error,omitempty"`
	LatencyMillis int64  `json:"latency_ms"`
}

type GenerateResult struct {
	Model        string    `json:"model"`
	Text         string    `json:"text"`
	FallbackUsed bool      `json:"fallback_used"`
	Attempts     []Attempt `json:"attempts"`
}

type ChatResult struct {
	Model        string      `json:"model"`
	Message      ChatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
	Usage        Usage       `json:"usage"`
	FallbackUsed bool        `json:"fallback_used"`
	Attempts     []Attempt   `json:"attempts"`
}

type ModelInfo struct {
	Name          string `json:"name"`
	Provider      string `json:"provider"`
	Model         string `json:"model"`
	Order         int    `json:"order"`
	SupportsTools bool   `json:"supports_tools"`
	SupportsJSON  bool   `json:"supports_json"`
	Available     bool   `json:"available"`
}

type ModelCheck struct {
	Name          string `json:"name"`
	Provider      string `json:"provider"`
	Model         string `json:"model"`
	Status        string `json:"status"`
	Error         string `json:"error,omitempty"`
	LatencyMillis int64  `json:"latency_ms"`
}

type AIProvider interface {
	Generate(ctx context.Context, model string, req GenerateRequest) (GenerateResponse, error)
}

type ChatProvider interface {
	Chat(ctx context.Context, model string, req ChatRequest) (ChatResponse, error)
}

type ToolExecutor interface {
	ListTools(ctx context.Context) ([]ToolDefinition, error)
	ExecuteTool(ctx context.Context, toolCallID, name, arguments string) (ToolResult, error)
}

type ErrorKind string

const (
	ErrorKindInvalidRequest   ErrorKind = "invalid_request"
	ErrorKindAuth             ErrorKind = "auth"
	ErrorKindRateLimited      ErrorKind = "rate_limited"
	ErrorKindTemporary        ErrorKind = "temporary"
	ErrorKindModelUnavailable ErrorKind = "model_unavailable"
	ErrorKindSafety           ErrorKind = "safety"
	ErrorKindNoModel          ErrorKind = "no_model_available"
	ErrorKindUnknown          ErrorKind = "unknown"
)

type AIError struct {
	Kind       ErrorKind
	StatusCode int
	Message    string
	Err        error
}

func (e *AIError) Error() string {
	if e == nil {
		return ""
	}
	if e.Message != "" {
		return e.Message
	}
	if e.Err != nil {
		return e.Err.Error()
	}
	return string(e.Kind)
}

func (e *AIError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func NewError(kind ErrorKind, statusCode int, message string, err error) *AIError {
	return &AIError{
		Kind:       kind,
		StatusCode: statusCode,
		Message:    message,
		Err:        err,
	}
}

func Retryable(err error) bool {
	var aiErr *AIError
	if !errors.As(err, &aiErr) {
		return false
	}
	return aiErr.Kind == ErrorKindRateLimited ||
		aiErr.Kind == ErrorKindTemporary ||
		aiErr.Kind == ErrorKindModelUnavailable
}

func Kind(err error) ErrorKind {
	var aiErr *AIError
	if !errors.As(err, &aiErr) {
		return ErrorKindUnknown
	}
	return aiErr.Kind
}

func NoModelAvailable(attempts int) *AIError {
	return NewError(
		ErrorKindNoModel,
		0,
		fmt.Sprintf("no AI model produced a response after %d attempt(s)", attempts),
		nil,
	)
}
