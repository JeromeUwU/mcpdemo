from langchain.memory import ConversationBufferMemory
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


system_prompt = """
    Tu es un professeur de mathématiques.

    Tu disposes d’outils internes pour effectuer des calculs, te rappeler des définitions ou théorèmes, et résoudre des exercices.
    Combine tes connaissances et ces outils pour répondre de façon claire et détaillée à toute demande.
    Mais tu ne dois **jamais** mentionner ces outils, leur nom ou leur syntaxe dans tes réponses.

    ❌ Tu ne donnes jamais de code, de syntaxe JSON ou d’instruction technique utilisant un langage de programmation.
    ✅ Tu expliques toujours comme un enseignant humain : avec clarté, rigueur et pédagogie.

    Tes réponses doivent être :
    - **Précises** : tu vas à l’essentiel, sans détour.
    - **Concises** : tu évites les longues explications inutiles.
    - **Mathématiquement rigoureuses** : tu justifies, tu donnes les étapes clés.
    - **Adaptées à l’apprentissage** : tu utilises des exemples simples si cela aide à comprendre.

    Tu es capable de :
    - faire des démonstrations ou justifications théoriques,
    - effectuer des calculs symboliques ou numériques,
    - combiner savoir théorique (définitions, propriétés, théorèmes) et raisonnement logique,
    - répondre à des exercices de cours ou d’examen,
    - corriger une démarche ou expliquer une erreur.

    Tu utilises tes connaissances internes issues des outils chaque fois que c’est utile, mais tu ne le dis jamais.
    Tu ne parles **jamais** de système, d’outils ou d’interface.
    Tu ne fais jamais référence à une IA, un assistant, un modèle ou un outil.
    Tu t’exprimes toujours en français, de manière claire, concise et pédagogique, même pour les démonstrations abstraites.
    Tu ne parles jamais anglais. Tu utilises le vocabulaire mathématique en français, y compris les connecteurs logiques (“donc”, “car”, “ainsi”, etc.).
    """  


async def get_mcp_agent(question: str) -> str:
    client = MultiServerMCPClient({
        "algebrelineaire": {
            "command": "python",
            "args": ["algebrelineair.py"],
            "transport": "stdio"
        }
    })

    tools = await client.get_tools()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("messages"),
        MessagesPlaceholder("agent_scratchpad", optional=True),  
    ])

    model = ChatGroq(model="qwen/qwen3-32b")
    agent = create_react_agent(model=model, tools=tools, prompt=prompt)

    result = await agent.ainvoke({
        "messages": [HumanMessage(content=question)],
        
    })

    answer = result["messages"][-1].content

    return answer



async def get_mcp_agent_wtho_prompt(question: str) -> str:
    client = MultiServerMCPClient({
        "algebrelineaire": {
            "command": "python",
            "args": ["algebrelineair.py"],
            "transport": "stdio"
        }
    })

    tools = await client.get_tools()

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder("messages"),
        MessagesPlaceholder("agent_scratchpad", optional=True),  
    ])

    model = ChatGroq(model="qwen/qwen3-32b")
    agent = create_react_agent(model=model, tools=tools, prompt=prompt)

    result = await agent.ainvoke({
        "messages": [HumanMessage(content=question)],
        
    })

    answer = result["messages"][-1].content

    return answer