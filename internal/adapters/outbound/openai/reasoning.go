package openai

import "github.com/frachea/ai-gateway/internal/domain"

// reasoningEffort returns the reasoning_effort value to send, if any. Groq
// and Mistral reject the field, or some of its values, on models that do not
// reason, and a 400 stops the fallback chain: only models documented to take
// it get it, with the values they accept.
func (c *Client) reasoningEffort(model string, effort domain.ReasoningEffort, requireParameters bool) (string, bool) {
	if effort == "" {
		return "", false
	}
	if c.openRouter {
		// OpenRouter takes every value and its providers ignore the field when
		// they cannot honour it, except under require_parameters, where it
		// would exclude every provider of a model that does not reason.
		return string(effort), !requireParameters
	}

	switch c.name {
	case "Groq":
		switch model {
		case "openai/gpt-oss-20b", "openai/gpt-oss-120b", "meta-models/muse-spark-open":
			// These always reason: low is their lowest setting.
			if effort == domain.ReasoningEffortNone {
				return string(domain.ReasoningEffortLow), true
			}
			return string(effort), true
		case "qwen/qwen3.8-27b":
			return string(effort), true
		}
	case "Mistral":
		switch model {
		case "mistral-small-2603", "mistral-medium-3-5":
			// Reasoning is on (high) or off (none), nothing in between.
			if effort == domain.ReasoningEffortNone {
				return string(domain.ReasoningEffortNone), true
			}
			return string(domain.ReasoningEffortHigh), true
		case "mistral-large-4-0":
			if effort == domain.ReasoningEffortNone {
				return string(domain.ReasoningEffortLow), true
			}
			return string(effort), true
		}
	}
	return "", false
}
