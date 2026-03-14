from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """
    Kamal Haasan[b] (born 7 November 1954) is an Indian filmmaker and politician, currently serving as a Member of Parliament, Rajya Sabha for Tamil Nadu.[5] He is an actor, director, producer, screenwriter, playback singer and lyricist who works primarily in Tamil cinema. He has also worked as an assistant director, choreographer, editor, make-up artist, narrator, television host, and a distributor of films. He founded a magazine, Maiam (lit. Center), which he edited, and has written over 100 poems and some books. In his cinematic career, he has made over 250 films in Tamil, Telugu, Malayalam, Hindi, Kannada and Bengali.[6] Haasan has won numerous accolades, including five National Film Awards,[c] twenty-one Filmfare Awards,[d] eleven Tamil Nadu State Film Awards,[e] and four Nandi Awards.[f] He was honoured with the Kalaimamani in 1978, the Padma Shri in 1990, the Padma Bhushan in 2014, and the Order of Arts and Letters (Chevalier) by the Government of France in 2016.[8] He was invited by the Academy of Motion Picture Arts and Sciences in 2025 to become a member of its actors' branch, for being one of the "exceptionally talented individuals having made indelible contributions to global filmmaking community."[9]

    Haasan received the CNN-IBN Indian of the Year Special Award, from the Prime Minister of India, Manmohan Singh, for completing 50 years in cinema in 2009. He was named one of the 50 most powerful Indians by India Today in 2017.[23] He has been conferred two Honorary Doctorates, one by Sathyabama University in 2005, one by Centurion University in 2019. He received the first A. T. Kovoor National Award for the Secular Artist in 2005, in acknowledgment of his humanist and philanthropic activities.[24] He was the first Tamil actor to convert his fan clubs into welfare associations, and has been consistently involved in many social services, including donating food and medicines to the needy, helping with children's education, and promoting blood and organ donation.[25] He was appointed an ambassador by the United Nations in 2007, for its joint campaign with the Tamil Nadu State AIDS Control Society to protect the rights of people living with HIV.[26] On 21 February 2018, Haasan launched a political party, Makkal Needhi Maiam (lit. People's Justice Centre).[27] On 25 July 2025, he took oath as a member of Rajya Sabha (Council of States), the upper house of the Parliament of India.
    """

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatOllama(temperature=0, model="llama3.2:1b")
    #llm = ChatOpenAI(temperature=0, model="gpt-5")
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
