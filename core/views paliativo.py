from django.shortcuts import render
from pathlib import Path
from pypdf import PdfReader
import os
import re
import unicodedata

# Importação da biblioteca dotenv para ler as chaves de API com segurança
from dotenv import load_dotenv

# Importações oficiais da biblioteca Agno
from agno.agent import Agent
from agno.models.openai import OpenAIChat

# Caminhos de arquivos baseados na estrutura do seu projeto Django
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / 'dados' / 'material.pdf'
TXT_CACHE_PATH = BASE_DIR / 'dados' / 'material_extraido.txt'

# Força o carregamento do arquivo .env localizado na raiz do projeto Django Agno
load_dotenv(BASE_DIR / '.env')

def remover_acentos_e_normalizar(texto):
    """
    Remove acentos, pontuação e converte para minúsculas.
    Isso garante que 'reunião' encontre 'reuniao' e 'Usuário' encontre 'usuario'.
    """
    if not texto:
        return ""
    texto_norm = unicodedata.normalize('NFD', texto)
    texto_sem_acentos = ''.join(ch for ch in texto_norm if unicodedata.category(ch) != 'Mn')
    return texto_sem_acentos.lower()

def extrair_texto_pdf_com_cache(caminho_pdf, caminho_cache):
    """
    Lê o PDF uma única vez, salva o conteúdo em formato TXT plano.
    Nas próximas execuções, lê o TXT instantaneamente para poupar processamento.
    """
    # Se o cache em TXT já existe, carrega direto dele (instantâneo)
    if caminho_cache.exists():
        try:
            return caminho_cache.read_text(encoding='utf-8')
        except Exception:
            pass

    # Se não existe, faz a extração física do PDF
    try:
        reader = PdfReader(caminho_pdf)
        texto_completo = ""
        for page in reader.pages:
            texto_página = page.extract_text()
            if texto_página:
                texto_completo += texto_página + "\n"
        
        # Salva no cache para a próxima consulta
        caminho_cache.write_text(texto_completo, encoding='utf-8')
        return texto_completo
    except Exception:
        return ""

def dividir_em_chunks(texto, tamanho_chunk=1800, sobreposicao=300):
    """
    Divide o texto completo em blocos menores com sobreposição
    para manter o contexto das frases intacto.
    """
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fim = inicio + tamanho_chunk
        chunks.append(texto[inicio:fim])
        inicio += tamanho_chunk - sobreposicao
    return chunks

def buscar_trechos_relevantes(pergunta, chunks, top_n=10):
    """
    Algoritmo de busca por relevância que ignora acentos e diferenças de caixa.
    Retorna os 10 melhores blocos para cobrir com segurança o tema perguntado.
    """
    # Normalização simples da pergunta para busca
    pergunta_normalizada = remover_acentos_e_normalizar(pergunta)
    palavras_busca = re.findall(r'\w+', pergunta_normalizada)
    
    # Remove stopwords comuns para focar nos termos reais de conteúdo
    stopwords = {'o', 'a', 'os', 'as', 'de', 'do', 'da', 'em', 'um', 'uma', 'que', 'com', 'para', 'como', 'se', 'no', 'na', 'nos', 'nas'}
    palavras_chave = [p for p in palavras_busca if p not in stopwords and len(p) > 2]
    
    if not palavras_chave:
        return chunks[:top_n]
        
    scores = []
    for chunk in chunks:
        # Normaliza o bloco de texto para fazer o batimento perfeito
        chunk_normalizado = remover_acentos_e_normalizar(chunk)
        score = 0
        for palavra in palavras_chave:
            # Conta a frequência da palavra-chave no bloco para pontuação
            score += chunk_normalizado.count(palavra)
        scores.append((score, chunk))
        
    # Ordena os blocos pelo score de relevância em ordem decrescente
    scores.sort(key=lambda x: x[0], reverse=True)
    
    # Retorna os blocos mais relevantes
    melhores_trechos = [trecho for score, trecho in scores[:top_n] if score > 0]
    
    # Fallback se nenhum bloco contiver as palavras-chave diretamente
    if not melhores_trechos:
        return chunks[:top_n]
        
    return melhores_trechos

def index(request):
    resposta = None
    
    if request.method == 'POST':
        pergunta = request.POST.get('pergunta')
        
        # 1. Validação de ambiente: Garante que a chave da OpenAI foi devidamente carregada na memória
        if not os.environ.get("OPENAI_API_KEY"):
            resposta = (
                "Nota do Sistema: A chave de API (OPENAI_API_KEY) não foi detectada. "
                "Verifique se o seu arquivo '.env' está com o nome correto e contém a chave válida."
            )
            return render(request, 'index.html', {'resposta': resposta})
        
        # 2. Validação física: Verifica se o usuário colocou o PDF na pasta correta
        if not PDF_PATH.exists():
            resposta = "Nota do Sistema: Por favor, inclua o seu arquivo 'material.pdf' dentro da pasta 'dados' para ativar a consulta."
            return render(request, 'index.html', {'resposta': resposta})
            
        # 3. Extração Otimizada: Lê o documento de forma inteligente (com cache)
        contexto_pdf_completo = extrair_texto_pdf_com_cache(PDF_PATH, TXT_CACHE_PATH)
        if not contexto_pdf_completo.strip():
            resposta = "Erro: Não foi possível ler o conteúdo do arquivo PDF ou ele está vazio. Verifique se o arquivo está corrompido."
            return render(request, 'index.html', {'resposta': resposta})
            
        try:
            # Definição da resposta padrão institucional sugerida para o Doutorado
            resposta_padrao_fallback = (
                "Esta pergunta não pôde ser respondida com base nos documentos científicos "
                "e manuais oficiais disponíveis atualmente no portal Palieduca. Por favor, "
                "reformule sua dúvida com foco em Cuidados Paliativos ou consulte nossa biblioteca."
            )

            # 4. RAG Otimizado: Divide o documento gigante em pedaços pequenos
            todos_os_chunks = dividir_em_chunks(contexto_pdf_completo)
            
            # 5. Filtragem Semântica Avançada (Ignorando acentos): Seleciona 10 trechos relevantes
            trechos_filtrados = buscar_trechos_relevantes(pergunta, todos_os_chunks, top_n=10)
            contexto_filtrado = "\n---\n".join(trechos_filtrados)

            # Inicialização do Agente do Agno configurado de forma ultra-precisa
            agent = Agent(
                model=OpenAIChat(id='gpt-4o-mini'),
                instructions=[
                    "Você é o Assistente Virtual do portal acadêmico Palieduca.",
                    "Sua tarefa é responder à pergunta do cidadão utilizando unicamente o CONTEXTO extraído do documento fornecido abaixo.",
                    "Não use conhecimentos externos que não estejam descritos no documento para responder à pergunta.",
                    "REGRA CRÍTICA DE CONTEXTO:",
                    f"Se a informação exata para responder à dúvida não estiver contida de forma clara no contexto abaixo, você DEVE responder EXATAMENTE com a seguinte frase padrão, sem alterar nenhuma palavra: '{resposta_padrao_fallback}'",
                    f"--- INÍCIO DO CONTEXTO DO DOCUMENTO ---\n{contexto_filtrado}\n--- FIM DO CONTEXTO ---"
                ]
            )
            
            # Obtendo a resposta do Agente de IA de forma segura e rápida
            response = agent.run(pergunta)
            resposta = response.content
            
        except Exception as e:
            resposta = f"Ocorreu um erro ao processar sua pergunta: {str(e)}"

    return render(request, 'index.html', {'resposta': resposta})