from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
load_dotenv()


def main():
    information = """
    Dario Amodei (born 1983) is an American artificial intelligence researcher and entrepreneur. He is the co-founder and CEO of Anthropic, the company behind the frontier large language model series Claude.[1] He was previously the vice president of research at OpenAI.[2][3]
    In his capacity as Anthropic's CEO, he often writes on the benefits and risks of advanced AI systems. He is a proponent of an "entente" strategy in which a coalition of democratic nations use advanced AI systems in military applications to achieve a decisive advantage over adversaries, while sharing the benefits with cooperating nations
    """

    prompt_template = """
     Given the information about a person:

     {information}

     Create:
     1. A short summary
     2. Two interesting facts about the person
     """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=prompt_template
    )

    #llm = ChatOpenAI(temperature=0, model="gpt-5")
    llm = ChatOllama(temperature=0, model="gemma3")
    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})

    print(response.content)


if __name__ == "__main__":
    main()
