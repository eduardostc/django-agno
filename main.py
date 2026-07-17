from agno.agent import Agent
from agno.models.openai import OpenAIChat
from dotenv import load_dotenv

load_dotenv()
#AGENTE DE IA
agent = Agent(
    name='Secretaria autonoma',
    description='Assistente virtual para atendimento ao cliente e agendamento de reuniões',
    model=OpenAIChat(id='gpt-4o-mini'),
    tools=[
      
    ]
)

agent.print_response('ola, como vai?')
#uv run main.py