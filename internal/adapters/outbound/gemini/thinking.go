package gemini

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/frachea/ai-gateway/internal/domain"
)

type thinkingConfig struct {
	ThinkingBudget *int   `json:"thinkingBudget,omitempty"`
	ThinkingLevel  string `json:"thinkingLevel,omitempty"`
}

// referenceBudgets are the thinking budgets Google's OpenAI compatibility
// layer gives each reasoning_effort on budget-based models. They also size
// the levels of level-based models against the output limit.
var referenceBudgets = map[domain.ReasoningEffort]int{
	domain.ReasoningEffortLow:    1024,
	domain.ReasoningEffortMedium: 8192,
	domain.ReasoningEffortHigh:   24576,
}

// unlistedThinkingModels are Gemini 3.x names missing from Google's thinking
// table: which levels they take is unknown, so they keep their default rather
// than risk a 400 that stops the fallback chain.
var unlistedThinkingModels = map[string]struct{}{
	"gemini-3.5-flash": {},
	"gemini-3.7-flash": {},
}

// thinkingConfigFor maps a reasoning effort onto the model's thinking
// controls. It returns nil when the effort is unset or the model family has
// no thinking control the gateway knows how to set.
//
// Thinking tokens count against maxOutputTokens, so when the client set one,
// thinking gets at most half of it: a budget is cut to that share, and a
// level is lowered until its reference budget fits.
func thinkingConfigFor(model string, effort domain.ReasoningEffort, maxOutputTokens *int) *thinkingConfig {
	if effort == "" {
		return nil
	}
	name := strings.ToLower(strings.TrimPrefix(strings.TrimSpace(model), "models/"))

	if strings.HasPrefix(name, "gemma-4") {
		// Gemma 4 only switches thinking on or off; high is its on level.
		if capEffort(effort, maxOutputTokens) == domain.ReasoningEffortNone {
			return &thinkingConfig{ThinkingLevel: "minimal"}
		}
		return &thinkingConfig{ThinkingLevel: "high"}
	}

	if _, unlisted := unlistedThinkingModels[name]; unlisted {
		return nil
	}
	major, minor, ok := geminiVersion(name)
	if !ok {
		return nil
	}
	switch {
	case major == 2 && minor == 5:
		return budgetThinking(name, effort, maxOutputTokens)
	case major >= 3:
		return levelThinking(name, major, minor, capEffort(effort, maxOutputTokens))
	default:
		return nil
	}
}

func budgetThinking(name string, effort domain.ReasoningEffort, maxOutputTokens *int) *thinkingConfig {
	minBudget, canDisable := 1, true
	switch {
	case strings.Contains(name, "-pro"):
		minBudget, canDisable = 128, false
	case strings.Contains(name, "flash-lite"):
		minBudget = 512
	}

	budget := 0
	if effort != domain.ReasoningEffortNone {
		budget = referenceBudgets[effort]
		if maxOutputTokens != nil && *maxOutputTokens/2 < budget {
			budget = *maxOutputTokens / 2
		}
	}
	if budget < minBudget {
		if canDisable {
			budget = 0
		} else {
			budget = minBudget
		}
	}
	return &thinkingConfig{ThinkingBudget: &budget}
}

func levelThinking(name string, major, minor int, effort domain.ReasoningEffort) *thinkingConfig {
	pro := strings.Contains(name, "-pro")
	switch effort {
	case domain.ReasoningEffortNone:
		// Gemini 3 and later cannot turn thinking off. minimal is the lowest
		// level where it exists: Gemini 3 Flash and Flash-Lite before 3.8.
		if major == 3 && minor < 8 && !pro {
			return &thinkingConfig{ThinkingLevel: "minimal"}
		}
		return &thinkingConfig{ThinkingLevel: "low"}
	case domain.ReasoningEffortMedium:
		if strings.HasPrefix(name, "gemini-3-pro") {
			return &thinkingConfig{ThinkingLevel: "high"}
		}
		return &thinkingConfig{ThinkingLevel: "medium"}
	default:
		return &thinkingConfig{ThinkingLevel: string(effort)}
	}
}

// capEffort lowers the effort until its reference budget fits in half the
// output limit.
func capEffort(effort domain.ReasoningEffort, maxOutputTokens *int) domain.ReasoningEffort {
	if maxOutputTokens == nil {
		return effort
	}
	order := []domain.ReasoningEffort{domain.ReasoningEffortHigh, domain.ReasoningEffortMedium, domain.ReasoningEffortLow}
	for i, candidate := range order {
		if candidate != effort {
			continue
		}
		for _, lower := range order[i:] {
			if referenceBudgets[lower] <= *maxOutputTokens/2 {
				return lower
			}
		}
		return domain.ReasoningEffortNone
	}
	return effort
}

// geminiVersion reads the version out of a "gemini-<major>[.<minor>]-..."
// model name.
func geminiVersion(name string) (int, int, bool) {
	rest, ok := strings.CutPrefix(name, "gemini-")
	if !ok {
		return 0, 0, false
	}
	version, _, _ := strings.Cut(rest, "-")
	majorText, minorText, hasMinor := strings.Cut(version, ".")
	major, err := strconv.Atoi(majorText)
	if err != nil {
		return 0, 0, false
	}
	minor := 0
	if hasMinor {
		if minor, err = strconv.Atoi(minorText); err != nil {
			return 0, 0, false
		}
	}
	return major, minor, true
}

// thinkingRejected matches Gemini's 400 for a thinking setting the model does
// not take. A request without one is better than losing the model, since a
// 400 also stops the fallback chain.
func thinkingRejected(err error) bool {
	var aiErr *domain.AIError
	if !errors.As(err, &aiErr) || aiErr.Kind != domain.ErrorKindInvalidRequest {
		return false
	}
	return strings.Contains(strings.ToLower(aiErr.Message), "think")
}

// emptyOutputMessage names the cause when thinking spent the whole output
// limit and left nothing to answer with.
func (r generateContentResponse) emptyOutputMessage(base string) string {
	if r.FirstFinishReason() == "MAX_TOKENS" && r.UsageMetadata.ThoughtsTokenCount > 0 {
		return fmt.Sprintf("%s: thinking used %d tokens and exhausted the output limit (finish reason MAX_TOKENS)", base, r.UsageMetadata.ThoughtsTokenCount)
	}
	return base
}
