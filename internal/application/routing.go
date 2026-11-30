package application

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/frachea/ai-gateway/internal/domain"
)

// Route is an operator-defined fallback chain, exposed to clients as the
// model alias "ai-gateway:<Name>". Unlike the built-in aliases it carries no
// implicit meaning: the operator decides which models are fit for the work
// the route is meant for (large models only, small models only, ...).
type Route struct {
	Name   string
	Models []string
}

// ToolRoute sends a request to a named route when one of its tools matches
// Pattern. Pattern is an exact tool name, or a prefix/suffix glob ("kube__*").
type ToolRoute struct {
	Pattern string
	Route   string
}

// bytesPerToken is deliberately on the generous side: underestimating a
// request only costs one failed attempt (what happened before limits
// existed), while overestimating would skip a model that could have answered.
const bytesPerToken = 4

// SetRoutes registers operator-defined routes. Built-in alias names are
// refused so an instance can never change what an existing alias resolves to.
func (s *AIService) SetRoutes(routes []Route) error {
	index := make(map[string][]string, len(routes))
	ordered := make([]Route, 0, len(routes))
	for _, route := range routes {
		name := strings.ToLower(strings.TrimSpace(route.Name))
		if name == "" || strings.ContainsAny(name, ": \t") {
			return fmt.Errorf("route name %q is invalid", route.Name)
		}
		for _, alias := range modelAliases {
			if alias.model == name {
				return fmt.Errorf("route name %q is reserved", name)
			}
		}
		if _, ok := index[name]; ok {
			return fmt.Errorf("route %q is defined twice", name)
		}
		models := normalizeModels(route.Models)
		if len(models) == 0 {
			return fmt.Errorf("route %q has no usable model", name)
		}
		index[name] = models
		ordered = append(ordered, Route{Name: name, Models: models})
	}
	s.routes = ordered
	s.routeIndex = index
	return nil
}

// SetToolRoutes registers tool-name routing rules, evaluated in order. It
// must be called after SetRoutes: every rule has to point at a known route.
func (s *AIService) SetToolRoutes(rules []ToolRoute) error {
	normalized := make([]ToolRoute, 0, len(rules))
	for _, rule := range rules {
		pattern := strings.TrimSpace(rule.Pattern)
		route := strings.ToLower(strings.TrimSpace(rule.Route))
		if pattern == "" {
			return errors.New("tool route pattern is empty")
		}
		if _, ok := s.routeIndex[route]; !ok {
			return fmt.Errorf("tool route %q points at unknown route %q", pattern, rule.Route)
		}
		normalized = append(normalized, ToolRoute{Pattern: pattern, Route: route})
	}
	s.toolRoutes = normalized
	return nil
}

// SetStickyToolModel makes the gateway-side tool loop prefer, on each round,
// the model that answered the previous one.
func (s *AIService) SetStickyToolModel(sticky bool) {
	s.stickyToolModel = sticky
}

// SetModelTokenLimits declares, per "provider:model" candidate, the largest
// request (in tokens) worth sending. Candidates without an entry are never
// skipped.
func (s *AIService) SetModelTokenLimits(limits map[string]int) {
	normalized := make(map[string]int, len(limits))
	for model, limit := range limits {
		model = strings.TrimSpace(model)
		if model != "" && limit > 0 {
			normalized[model] = limit
		}
	}
	s.tokenLimits = normalized
}

func (s *AIService) routeChain(name string) ([]string, bool) {
	models, ok := s.routeIndex[name]
	if !ok {
		return nil, false
	}
	return append([]string(nil), models...), true
}

func isBuiltinAlias(model string) bool {
	switch strings.ToLower(strings.TrimSpace(model)) {
	case AliasAuto, AliasTools, AliasJSON:
		return true
	default:
		return false
	}
}

// toolRouteChain returns the chain of the first tool route matching the
// request. A tool forced through tool_choice is the only one that can be
// called, so it alone is matched; otherwise every offered tool is.
func (s *AIService) toolRouteChain(req domain.ChatRequest) ([]string, bool) {
	if len(s.toolRoutes) == 0 {
		return nil, false
	}
	names := []string{}
	if forced := forcedToolName(req.ToolChoice); forced != "" {
		names = append(names, forced)
	} else {
		names = offeredToolNames(req.Tools)
	}
	if len(names) == 0 {
		return nil, false
	}
	for _, rule := range s.toolRoutes {
		for _, name := range names {
			if matchToolPattern(rule.Pattern, name) {
				return s.routeChain(rule.Route)
			}
		}
	}
	return nil, false
}

func forcedToolName(raw json.RawMessage) string {
	if !rawJSONHasValue(raw) {
		return ""
	}
	name, err := openAIToolName(raw)
	if err != nil {
		return ""
	}
	return name
}

func offeredToolNames(raw json.RawMessage) []string {
	if !rawJSONHasValue(raw) {
		return nil
	}
	var tools []json.RawMessage
	if err := json.Unmarshal(raw, &tools); err != nil {
		return nil
	}
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		if name, err := openAIToolName(tool); err == nil && name != "" {
			names = append(names, name)
		}
	}
	return names
}

func matchToolPattern(pattern, name string) bool {
	if pattern == "*" || pattern == name {
		return true
	}
	if prefix, ok := strings.CutSuffix(pattern, "*"); ok && strings.HasPrefix(name, prefix) {
		return true
	}
	if suffix, ok := strings.CutPrefix(pattern, "*"); ok && strings.HasSuffix(name, suffix) {
		return true
	}
	return false
}

// fitting drops the candidates whose declared limit is below the estimated
// request size, and reports each as a "skipped" attempt so the caller can
// see why a model it expected was never tried.
func (s *AIService) fitting(models []string, estimate int) ([]string, []domain.Attempt) {
	if len(s.tokenLimits) == 0 {
		return models, nil
	}
	kept := make([]string, 0, len(models))
	var skipped []domain.Attempt
	for _, model := range models {
		limit, ok := s.tokenLimits[model]
		if !ok || estimate <= limit {
			kept = append(kept, model)
			continue
		}
		skipped = append(skipped, domain.Attempt{
			Model:  model,
			Status: "skipped",
			Error:  fmt.Sprintf("request is about %d tokens, above the %d configured for this model", estimate, limit),
		})
	}
	return kept, skipped
}

func estimateChatTokens(req domain.ChatRequest) int {
	size := len(req.Tools) + len(req.ResponseSchema)
	for _, message := range req.Messages {
		size += len(message.Content) + len(message.ToolCalls)
	}
	return size / bytesPerToken
}

func estimateGenerateTokens(req domain.GenerateRequest) int {
	return (len(req.Prompt) + len(req.System) + len(req.ResponseSchema)) / bytesPerToken
}

// preferFirst moves preferred to the head of models when it is part of the
// chain, leaving the rest in order.
func preferFirst(models []string, preferred string) []string {
	if preferred == "" {
		return models
	}
	for i, model := range models {
		if model != preferred {
			continue
		}
		if i == 0 {
			return models
		}
		reordered := make([]string, 0, len(models))
		reordered = append(reordered, preferred)
		reordered = append(reordered, models[:i]...)
		return append(reordered, models[i+1:]...)
	}
	return models
}

func succeededModel(attempts []domain.Attempt) string {
	for i := len(attempts) - 1; i >= 0; i-- {
		if attempts[i].Status == "success" {
			return attempts[i].Model
		}
	}
	return ""
}
