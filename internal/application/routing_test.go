package application

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/frachea/ai-gateway/internal/domain"
)

// recordingProvider answers every chat with a fixed script per model and
// remembers which candidates were tried, in order.
type recordingProvider struct {
	tried   []string
	efforts []domain.ReasoningEffort
	failAt  map[string]int
	calls   map[string]int
	reply   func(call int) domain.ChatResponse
	total   int
}

func (p *recordingProvider) Generate(_ context.Context, model string, _ domain.GenerateRequest) (domain.GenerateResponse, error) {
	p.tried = append(p.tried, model)
	return domain.GenerateResponse{Model: model, Text: "ok"}, nil
}

func (p *recordingProvider) Chat(_ context.Context, model string, req domain.ChatRequest) (domain.ChatResponse, error) {
	p.tried = append(p.tried, model)
	p.efforts = append(p.efforts, req.ReasoningEffort)
	if p.calls == nil {
		p.calls = map[string]int{}
	}
	p.calls[model]++
	if n, ok := p.failAt[model]; ok && p.calls[model] <= n {
		return domain.ChatResponse{}, domain.NewError(domain.ErrorKindRateLimited, 429, "quota exceeded", nil)
	}
	p.total++
	if p.reply != nil {
		response := p.reply(p.total)
		response.Model = model
		return response, nil
	}
	return domain.ChatResponse{Model: model, Message: domain.ChatMessage{Role: "assistant", Content: json.RawMessage(`"ok"`)}}, nil
}

func userMessage(text string) []domain.ChatMessage {
	content, _ := json.Marshal(text)
	return []domain.ChatMessage{{Role: "user", Content: content}}
}

func toolsJSON(names ...string) json.RawMessage {
	tools := make([]map[string]any, 0, len(names))
	for _, name := range names {
		tools = append(tools, map[string]any{"type": "function", "function": map[string]any{"name": name}})
	}
	raw, _ := json.Marshal(tools)
	return raw
}

func routedService(t *testing.T, provider domain.AIProvider) *AIService {
	t.Helper()
	service, err := NewAIService(provider, []string{"p:auto-a", "p:auto-b"}, []string{"p:tool-a", "p:tool-b"})
	if err != nil {
		t.Fatal(err)
	}
	err = service.SetRoutes([]Route{
		{Name: "heavy", Models: []string{"p:big-a", "p:big-b"}},
		{Name: "light", Models: []string{"p:small-a"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return service
}

// The compatibility contract: an instance that sets none of the new options
// resolves and lists models exactly as before.
func TestNoRoutingConfigLeavesResolutionUnchanged(t *testing.T) {
	provider := &recordingProvider{}
	service, err := NewAIService(provider, []string{"p:auto-a"}, []string{"p:tool-a"}, []string{"p:json-a"})
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		req  domain.ChatRequest
		want string
	}{
		{"no model", domain.ChatRequest{}, "p:auto-a"},
		{"no model with tools", domain.ChatRequest{Tools: toolsJSON("emit")}, "p:tool-a"},
		{"auto alias", domain.ChatRequest{Model: AliasAuto}, "p:auto-a"},
		{"tools alias", domain.ChatRequest{Model: AliasTools}, "p:tool-a"},
		{"json alias", domain.ChatRequest{Model: AliasJSON}, "p:json-a"},
		{"pinned", domain.ChatRequest{Model: "p:other"}, "p:other"},
		{"unknown alias-like name is passed through", domain.ChatRequest{Model: "ai-gateway:heavy"}, "ai-gateway:heavy"},
	}
	for _, tc := range cases {
		models, err := service.chatModelsFor(tc.req)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !reflect.DeepEqual(models, []string{tc.want}) {
			t.Fatalf("%s: expected [%s], got %v", tc.name, tc.want, models)
		}
	}

	names := []string{}
	for _, model := range service.Models() {
		names = append(names, model.Name)
	}
	want := []string{AliasAuto, AliasJSON, AliasTools, "p:auto-a", "p:tool-a", "p:json-a"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("expected model list %v, got %v", want, names)
	}
}

func TestNamedRouteResolvesAsAlias(t *testing.T) {
	provider := &recordingProvider{failAt: map[string]int{"p:big-a": 1}}
	service := routedService(t, provider)

	result, err := service.Chat(context.Background(), domain.ChatRequest{Model: "ai-gateway:heavy", Messages: userMessage("hi")})
	if err != nil {
		t.Fatal(err)
	}
	if result.Model != "p:big-b" {
		t.Fatalf("expected fallback inside the route, got %q", result.Model)
	}
	if !reflect.DeepEqual(provider.tried, []string{"p:big-a", "p:big-b"}) {
		t.Fatalf("route left its own chain: %v", provider.tried)
	}
}

func TestNamedRouteNeverFallsOutsideItsChain(t *testing.T) {
	provider := &recordingProvider{failAt: map[string]int{"p:small-a": 99}}
	service := routedService(t, provider)

	_, err := service.Chat(context.Background(), domain.ChatRequest{Model: "ai-gateway:light", Messages: userMessage("hi")})
	if domain.Kind(err) != domain.ErrorKindNoModel {
		t.Fatalf("expected no_model_available, got %v", err)
	}
	if !reflect.DeepEqual(provider.tried, []string{"p:small-a"}) {
		t.Fatalf("expected only the route's model to be tried, got %v", provider.tried)
	}
}

func TestRoutesAreListedAfterBuiltinAliases(t *testing.T) {
	service := routedService(t, &recordingProvider{})

	names := []string{}
	for _, model := range service.Models() {
		names = append(names, model.Name)
	}
	want := []string{
		AliasAuto, AliasJSON, AliasTools, "ai-gateway:heavy", "ai-gateway:light",
		"p:auto-a", "p:auto-b", "p:tool-a", "p:tool-b", "p:big-a", "p:big-b", "p:small-a",
	}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("expected %v, got %v", want, names)
	}
}

func TestSetRoutesRejectsReservedAndBrokenRoutes(t *testing.T) {
	service := routedService(t, &recordingProvider{})

	for _, routes := range [][]Route{
		{{Name: "tools", Models: []string{"p:x"}}},
		{{Name: "AUTO", Models: []string{"p:x"}}},
		{{Name: "a:b", Models: []string{"p:x"}}},
		{{Name: "empty", Models: nil}},
		{{Name: "dup", Models: []string{"p:x"}}, {Name: "dup", Models: []string{"p:y"}}},
	} {
		if err := service.SetRoutes(routes); err == nil {
			t.Fatalf("expected %v to be rejected", routes)
		}
	}
	if err := service.SetToolRoutes([]ToolRoute{{Pattern: "emit", Route: "missing"}}); err == nil {
		t.Fatal("expected a tool route to an unknown route to be rejected")
	}
}

func TestToolRouteOverridesOnlyUnpinnedRequests(t *testing.T) {
	service := routedService(t, &recordingProvider{})
	if err := service.SetToolRoutes([]ToolRoute{{Pattern: "emit_flow_draft", Route: "heavy"}, {Pattern: "kube__*", Route: "light"}}); err != nil {
		t.Fatal(err)
	}
	heavy := []string{"p:big-a", "p:big-b"}

	cases := []struct {
		name string
		req  domain.ChatRequest
		want []string
	}{
		{"no model", domain.ChatRequest{Tools: toolsJSON("read_catalog", "emit_flow_draft")}, heavy},
		{"builtin alias", domain.ChatRequest{Model: AliasTools, Tools: toolsJSON("emit_flow_draft")}, heavy},
		{"glob", domain.ChatRequest{Tools: toolsJSON("kube__get_pods")}, []string{"p:small-a"}},
		{"first rule wins", domain.ChatRequest{Tools: toolsJSON("kube__get_pods", "emit_flow_draft")}, heavy},
		{"no matching tool", domain.ChatRequest{Tools: toolsJSON("read_catalog")}, []string{"p:tool-a", "p:tool-b"}},
		{"pinned model", domain.ChatRequest{Model: "p:mine", Tools: toolsJSON("emit_flow_draft")}, []string{"p:mine"}},
		{"models list", domain.ChatRequest{Models: []string{"p:mine"}, Tools: toolsJSON("emit_flow_draft")}, []string{"p:mine"}},
		{"named route", domain.ChatRequest{Model: "ai-gateway:light", Tools: toolsJSON("emit_flow_draft")}, []string{"p:small-a"}},
		{
			"forced tool is the only one matched",
			domain.ChatRequest{
				Tools:      toolsJSON("read_catalog", "emit_flow_draft"),
				ToolChoice: json.RawMessage(`{"type":"function","function":{"name":"read_catalog"}}`),
			},
			[]string{"p:tool-a", "p:tool-b"},
		},
		{
			"tool_choice required still matches offered tools",
			domain.ChatRequest{Tools: toolsJSON("emit_flow_draft"), ToolChoice: json.RawMessage(`"required"`)},
			heavy,
		},
	}
	for _, tc := range cases {
		models, err := service.chatModelsFor(tc.req)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !reflect.DeepEqual(models, tc.want) {
			t.Fatalf("%s: expected %v, got %v", tc.name, tc.want, models)
		}
	}
}

func TestModelBelowTheRequestSizeIsSkipped(t *testing.T) {
	provider := &recordingProvider{}
	service := routedService(t, provider)
	service.SetModelTokenLimits(map[string]int{"p:big-a": 100})

	big := strings.Repeat("x", 4000)
	result, err := service.Chat(context.Background(), domain.ChatRequest{Model: "ai-gateway:heavy", Messages: userMessage(big)})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(provider.tried, []string{"p:big-b"}) {
		t.Fatalf("expected the limited model to be skipped, got %v", provider.tried)
	}
	if len(result.Attempts) != 2 || result.Attempts[0].Status != "skipped" || result.Attempts[0].Model != "p:big-a" {
		t.Fatalf("expected a skipped attempt to be reported, got %#v", result.Attempts)
	}

	provider.tried = nil
	if _, err := service.Chat(context.Background(), domain.ChatRequest{Model: "ai-gateway:heavy", Messages: userMessage("hi")}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(provider.tried, []string{"p:big-a"}) {
		t.Fatalf("expected a small request to use the limited model, got %v", provider.tried)
	}
}

func TestEveryModelTooSmallFailsWithoutCallingAProvider(t *testing.T) {
	provider := &recordingProvider{}
	service := routedService(t, provider)
	service.SetModelTokenLimits(map[string]int{"p:small-a": 10})

	result, err := service.Generate(context.Background(), domain.GenerateRequest{Model: "ai-gateway:light", Prompt: strings.Repeat("x", 400)})
	if domain.Kind(err) != domain.ErrorKindNoModel {
		t.Fatalf("expected no_model_available, got %v", err)
	}
	if len(provider.tried) != 0 {
		t.Fatalf("expected no provider call, got %v", provider.tried)
	}
	if len(result.Attempts) != 1 || result.Attempts[0].Status != "skipped" {
		t.Fatalf("expected the skip to be reported, got %#v", result.Attempts)
	}
}

func toolLoopService(t *testing.T, provider *recordingProvider, sticky bool) *AIService {
	t.Helper()
	// The first round answers with a tool call, the second with text.
	provider.reply = func(call int) domain.ChatResponse {
		if call == 1 {
			return domain.ChatResponse{Message: domain.ChatMessage{
				Role:      "assistant",
				ToolCalls: json.RawMessage(`[{"id":"c1","type":"function","function":{"name":"smoke__echo","arguments":"{}"}}]`),
			}}
		}
		return domain.ChatResponse{Message: domain.ChatMessage{Role: "assistant", Content: json.RawMessage(`"done"`)}}
	}
	// p:tool-a fails once, so round one is answered by p:tool-b. Its cooldown
	// is cleared before round two to isolate stickiness from model health.
	provider.failAt = map[string]int{"p:tool-a": 1}
	service := routedService(t, provider)
	service.SetToolExecutor(&healingExecutor{
		fakeToolExecutor: fakeToolExecutor{tools: []domain.ToolDefinition{{Name: "smoke__echo"}}, result: domain.ToolResult{Content: "pong"}},
		heal:             func() { service.health.recordSuccess("p:tool-a") },
	}, 4)
	service.SetStickyToolModel(sticky)
	return service
}

type healingExecutor struct {
	fakeToolExecutor
	heal func()
}

func (e *healingExecutor) ExecuteTool(ctx context.Context, toolCallID, name, arguments string) (domain.ToolResult, error) {
	e.heal()
	return e.fakeToolExecutor.ExecuteTool(ctx, toolCallID, name, arguments)
}

func TestStickyToolModelKeepsTheAnsweringModelAcrossRounds(t *testing.T) {
	provider := &recordingProvider{}
	service := toolLoopService(t, provider, true)

	result, err := service.Chat(context.Background(), domain.ChatRequest{Messages: userMessage("hi")})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"p:tool-a", "p:tool-b", "p:tool-b"}; !reflect.DeepEqual(provider.tried, want) {
		t.Fatalf("expected %v, got %v", want, provider.tried)
	}
	if result.Model != "p:tool-b" {
		t.Fatalf("expected the sticky model to answer, got %q", result.Model)
	}
}

func TestToolLoopIsNotStickyByDefault(t *testing.T) {
	provider := &recordingProvider{}
	service := toolLoopService(t, provider, false)

	if _, err := service.Chat(context.Background(), domain.ChatRequest{Messages: userMessage("hi")}); err != nil {
		t.Fatal(err)
	}
	if want := []string{"p:tool-a", "p:tool-b", "p:tool-a"}; !reflect.DeepEqual(provider.tried, want) {
		t.Fatalf("expected the chain order to be kept, got %v", provider.tried)
	}
}

func TestPreferFirstOnlyReordersTheChain(t *testing.T) {
	models := preferFirst([]string{"a", "b", "c"}, "c")
	if !reflect.DeepEqual(models, []string{"c", "a", "b"}) {
		t.Fatalf("unexpected order %v", models)
	}
	if got := preferFirst([]string{"a", "b"}, "gone"); !reflect.DeepEqual(got, []string{"a", "b"}) {
		t.Fatalf("a model outside the chain must not be added, got %v", got)
	}
}

func TestReasoningEffortReachesEveryAttempt(t *testing.T) {
	cases := []struct {
		name  string
		setup func(*testing.T, *recordingProvider) *AIService
		req   domain.ChatRequest
		tried []string
	}{
		{
			name: "named route with fallback",
			setup: func(t *testing.T, provider *recordingProvider) *AIService {
				provider.failAt = map[string]int{"p:big-a": 1}
				return routedService(t, provider)
			},
			req:   domain.ChatRequest{Model: "ai-gateway:heavy"},
			tried: []string{"p:big-a", "p:big-b"},
		},
		{
			name: "tool route",
			setup: func(t *testing.T, provider *recordingProvider) *AIService {
				service := routedService(t, provider)
				if err := service.SetToolRoutes([]ToolRoute{{Pattern: "emit_flow_draft", Route: "light"}}); err != nil {
					t.Fatal(err)
				}
				return service
			},
			req:   domain.ChatRequest{Tools: toolsJSON("emit_flow_draft")},
			tried: []string{"p:small-a"},
		},
		{
			name: "every round of the tool loop",
			setup: func(t *testing.T, provider *recordingProvider) *AIService {
				return toolLoopService(t, provider, true)
			},
			tried: []string{"p:tool-a", "p:tool-b", "p:tool-b"},
		},
		{
			name: "client-managed tools",
			setup: func(t *testing.T, provider *recordingProvider) *AIService {
				service := toolLoopService(t, provider, false)
				provider.reply = nil
				return service
			},
			req:   domain.ChatRequest{Tools: toolsJSON("client_tool"), DisableServerTools: true},
			tried: []string{"p:tool-a", "p:tool-b"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			provider := &recordingProvider{}
			service := tc.setup(t, provider)
			service.SetRequestBudget(time.Minute)

			req := tc.req
			req.Messages = userMessage("hi")
			req.ReasoningEffort = domain.ReasoningEffortLow
			if _, err := service.Chat(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(provider.tried, tc.tried) {
				t.Fatalf("expected attempts %v, got %v", tc.tried, provider.tried)
			}
			for i, effort := range provider.efforts {
				if effort != domain.ReasoningEffortLow {
					t.Fatalf("attempt %d on %s lost the effort: %q", i+1, provider.tried[i], effort)
				}
			}
		})
	}
}
