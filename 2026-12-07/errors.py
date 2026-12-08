class AgentError(Exception):
    pass


class ConfigError(AgentError):
    pass


class LLMError(AgentError):
    pass
