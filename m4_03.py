import os

from dotenv import load_dotenv
from langchain_classic import hub
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model='meta-llama/llama-4-scout-17b-16e-instruct',
    api_key=os.getenv('GROQ_API_KEY'),
    temperature=0.0,
)

db = SQLDatabase.from_uri('sqlite:///ipca.db')
# print(db.get_usable_table_names())

toolkit = SQLDatabaseToolkit(db=db, llm=model)

tools = toolkit.get_tools()

# system_prompt = hub.pull("hwchase17/react")


# Usando create_sql_agent que é específico para SQL e funciona melhor com SQLDatabaseToolkit
agent = create_sql_agent(llm=model, toolkit=toolkit, verbose=True)

question = input('Digite a pergunta: ')

# create_sql_agent espera o input diretamente como string, não como dicionário
prompt_text = f"""Use as ferramentas disponiveis para responder perguntas relacionadas ao historico de IPCA ao longo do tempo.
Responde tudo em portugues brasileiro.
Pergunta: {question}"""

output = agent.invoke({'input': prompt_text})
print(
    output.get(
        'output', output.content if hasattr(output, 'content') else output
    )
)
