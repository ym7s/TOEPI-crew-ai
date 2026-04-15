
import os
from langchain_google_genai import ChatGoogleGenerativeAI

# Configure sua chave de API do Google AI Studio
os.environ["GOOGLE_API_KEY"] = "SUA CHAVE"

# Instanciando o Gemini como o motor de inteligência
gemini_llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

"""### 3. Definindo Ferramentas (Tools)
As **Tools** são habilidades especiais ou dispositivos que permitem aos agentes realizar tarefas que vão além da sua capacidade inata de linguagem, como acessar a internet ou ler arquivos.
"""

!pip install -q duckduckgo-search
!pip install langchain_community

!pip install -U ddgs

from langchain_community.tools import DuckDuckGoSearchRun
# Inicializa a ferramenta
search_tool = DuckDuckGoSearchRun()

"""
### 4. Criando os Agentes (Agents)
Um **Agente** é uma entidade autônoma com um **Papel (Role)**, uma **Meta (Goal)** e um **Histórico (Backstory)** que define sua personalidade e comportamento.
"""

!pip install -q crewai crewai[tools]

from crewai import Agent
from crewai.tools import tool

# Converte a ferramenta LangChain para o formato CrewAI com o decorator @tool
@tool('DuckDuckGoSearch')
def search_tool_for_crewai(query: str) -> str:
    """Realiza buscas na web usando o DuckDuckGo. Util para encontrar informacoes atuais."""
    return search_tool.run(query)

# Agente Pesquisador: focado em coleta de dados
pesquisador = Agent(
    role='Analista de Mercado',
    goal='Identificar as principais tendencias de IA em 2024',
    backstory='Voce e um especialista em tecnologia disruptiva com olhar critico para inovacoes.',
    tools=[search_tool_for_crewai],
    verbose=True,
    llm='gemini-1.5-flash' # Define LLM como string
)

# Agente Escritor: focado em transformar dados em texto
escritor = Agent(
    role='Redator Tecnico',
    goal='Escrever um post de blog sobre as tendencias encontradas',
    backstory='Voce e um escritor talentoso que transforma dados complexos em artigos cativantes.',
    verbose=True,
    llm='gemini-1.5-flash' # Define LLM como string
)

"""
### 5. Definindo as Tarefas (Tasks)
As **Tarefas** são descrições claras das atividades, contendo um roteiro detalhado do que o agente deve fazer e qual o **Resultado Esperado (Expected Output)**.
"""

from crewai import Task

# Tarefa 1: Pesquisa detalhada
tarefa_pesquisa = Task(
    description='Pesquise na web sobre as 3 maiores tendências de IA para o próximo ano.',
    expected_output='Um relatório resumido com as 3 tendências e suas fontes.',
    agent=pesquisador
)

# Tarefa 2: Redação baseada na pesquisa
tarefa_escrita = Task(
    description='Com base no relatório de pesquisa, redija um post para blog em Markdown.',
    expected_output='Um post formatado em Markdown pronto para publicação.',
    agent=escritor
)

"""### 6. Orquestrando a Tripulação (Crew) e Fluxo (Process)
A **Crew** agrupa os agentes e tarefas em uma unidade coesa para trabalhar de forma colaborativa. O **Process** define como o trabalho flui: o processo **Sequencial** executa as tarefas uma após a outra, enquanto o **Hierárquico** utiliza um "gerente" para delegar.

Os **Flows** (Fluxos) permitem orquestrar etapas de forma mais robusta, gerenciando o estado e persistindo a execução.
"""

from crewai import Crew, Process

# Formando a tripulação
equipe_ia = Crew(
    agents=[pesquisador, escritor],
    tasks=[tarefa_pesquisa, tarefa_escrita],
    process=Process.sequential, # Define a ordem de execução
    verbose=True,
    llm='gemini-1.5-flash' # Definindo o LLM no nível da Crew como string
)

# Iniciando o trabalho através do comando kickoff
resultado_final = equipe_ia.kickoff()

print("\n########## RESULTADO DA MISSÃO ##########")
print(resultado_final)