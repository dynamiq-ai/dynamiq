"""Example demonstrating the use of FlooSandbox with an Agent.

This example shows how to configure an agent with Floo sandbox for:
- Remote file storage in an isolated Floo environment
- File read/write/search/list operations via sandbox tools
- Shell command execution via SandboxShellTool

Prerequisites:
- Floo API key (set via FLOO_KEY environment variable or pass directly)
- Install the sandboxes extra: pip install "dynamiq[sandboxes]"
"""

import os

from dynamiq import Workflow
from dynamiq.callbacks import TracingCallbackHandler
from dynamiq.connections import Floo as FlooConnection
from dynamiq.flows import Flow
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableConfig
from dynamiq.sandboxes import SandboxConfig
from dynamiq.sandboxes.floo import FlooSandbox
from dynamiq.utils.logger import logger
from examples.llm_setup import setup_llm

AGENT_ROLE = """
You are a helpful assistant that can execute shell commands in a remote sandbox environment.
 Use write tool to write to the sandox
"""

EXAMPLE_QUERY = """
1. Create a file called 'hello.py' with a Python script that prints "Hello from Floo!"
2. Edit it with edit action, by changing it to 'Hello from Floo!!!'
3. Run the script: python hello.py
4. Show the output
"""


def setup_agent(floo_api_key: str = None) -> tuple[Agent, FlooSandbox]:
    """
    Set up and return an agent configured with Floo sandbox.

    Args:
        floo_api_key: Floo API key. If None, will use FLOO_KEY environment variable.

    Returns:
        tuple: (Agent, FlooSandbox) - Configured agent and sandbox backend.
    """
    api_key = floo_api_key or os.getenv("FLOO_KEY")
    if not api_key:
        raise ValueError("Floo API key is required. Set FLOO_KEY environment variable or pass it directly.")

    llm = setup_llm(model_provider="gpt", model_name="gpt-6.1-sol", temperature=0.2)

    floo_connection = FlooConnection(api_key=api_key)

    # Create Floo sandbox backend
    floo_sandbox = FlooSandbox(
        connection=floo_connection,
        timeout=3600,  # 1 hour timeout
        base_path="/home/user",
    )

    sandbox_config = SandboxConfig(
        enabled=True,
        backend=floo_sandbox,
    )

    agent = Agent(
        name="FlooSandboxAgent",
        id="floo-sandbox-agent",
        llm=llm,
        sandbox=sandbox_config,
        role=AGENT_ROLE,
        inference_mode=InferenceMode.XML,
        max_loops=10,
    )

    return agent, floo_sandbox


def run_workflow(
    agent: Agent = None,
    sandbox: FlooSandbox = None,
    input_prompt: str = EXAMPLE_QUERY,
) -> str:
    """
    Run the agent workflow with Floo sandbox.

    Args:
        agent: The agent to use. If None, will create a new one.
        sandbox: The Floo sandbox backend. If None, will be created with agent.
        input_prompt: The input prompt for the agent.

    Returns:
        str: The agent's output content.
    """
    if agent is None:
        agent, sandbox = setup_agent()

    tracing = TracingCallbackHandler()
    wf = Workflow(flow=Flow(nodes=[agent]))

    try:
        result = wf.run(
            input_data={"input": input_prompt},
            config=RunnableConfig(callbacks=[tracing]),
        )

        output = result.output[agent.id]["output"]["content"]
        print(f"\n=== Agent Output ===\n{output}")

        return output

    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        return f"Error: {e}"

    finally:
        if sandbox:
            try:
                sandbox.close(kill=True)
                print("\nFloo sandbox closed successfully.")
            except Exception as e:
                logger.warning(f"Failed to close Floo sandbox: {e}")


if __name__ == "__main__":
    print("=== Floo Sandbox Agent Example ===\n")

    if not os.getenv("FLOO_KEY"):
        print("Warning: FLOO_KEY environment variable not set.")
        print("Please set it before running this example:")
        print("  export FLOO_KEY='your-api-key'\n")
        exit(1)

    result = run_workflow()
