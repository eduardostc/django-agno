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

# Caminhos de arquivos baseados na estrutura do seu projeto Django de Produção
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / 'dados' / 'material.pdf'
TXT_CACHE_PATH = BASE_DIR / 'dados' / 'material_extraido.txt'

# Força o carregamento do arquivo .env localizado na raiz do projeto
load_dotenv(BASE_DIR / '.env')

def remover_acentos_e_normalizar(texto):
    """
    Remove acentos, pontuação e converte para minúsculas.
    Garante resiliência na busca por palavras-chave em português.
    """
    if not texto:
        return ""
    texto_norm = unicodedata.normalize('NFD', texto)
    texto_sem_acentos = ''.join(ch for ch in texto_norm if unicodedata.category(ch) != 'Mn')
    return texto_sem_acentos.lower()

def extrair_texto_pdf_com_cache(caminho_pdf, caminho_cache):
    """
    Lê o PDF e salva em cache TXT. Se um novo PDF for carregado (data de modificação mais recente),
    o cache é invalidado e gerado novamente de forma automática.
    """
    # Verifica se o cache é válido comparando datas de modificação
    if caminho_cache.exists() and caminho_pdf.exists():
        if caminho_pdf.stat().st_mtime <= caminho_cache.stat().st_mtime:
            try:
                return caminho_cache.read_text(encoding='utf-8')
            except Exception:
                pass

    # Caso contrário, extrai e gera um novo cache limpo
    try:
        reader = PdfReader(caminho_pdf)
        texto_completo = ""
        for page in reader.pages:
            texto_página = page.extract_text()
            if texto_página:
                texto_completo += texto_página + "\n"
        
        # Salva para as próximas consultas rápidas
        caminho_cache.write_text(texto_completo, encoding='utf-8')
        return texto_completo
    except Exception:
        return ""

def dividir_em_chunks(texto, tamanho_chunk=1800, sobreposicao=300):
    """
    Divide o texto em blocos menores com sobreposição para manter o contexto
    das frases e parágrafos sem quebras abruptas.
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
    Algoritmo de busca por relevância com normalização de radicais.
    Mapeia variações verbais e garante correspondência precisa no RAG.
    """
    pergunta_normalizada = remover_acentos_e_normalizar(pergunta)
    palavras_busca = re.findall(r'\w+', pergunta_normalizada)
    
    # Stopwords comuns do português para evitar ruídos de relevância
    stopwords = {
        'o', 'a', 'os', 'as', 'de', 'do', 'da', 'em', 'um', 'uma', 'que', 'com', 'para', 'como', 
        'se', 'no', 'na', 'nos', 'nas', 'por', 'mais', 'ao', 'aos', 'pelo', 'pela'
    }
    palavras_chave = [p for p in palavras_busca if p not in stopwords and len(p) > 1]
    
    if not palavras_chave:
        return []
        
    # Gera radicais simples para capturar variações gramaticais
    termos_busca = []
    for p in palavras_chave:
        termos_busca.append(p)
        if len(p) > 4:
            termos_busca.append(p[:4])  # Prefixo de 4 caracteres
            
    termos_busca = list(set(termos_busca))
    
    scores = []
    for chunk in chunks:
        chunk_normalizado = remover_acentos_e_normalizar(chunk)
        score = 0
        for termo in termos_busca:
            count = chunk_normalizado.count(termo)
            if count > 0:
                # Termos completos possuem maior peso na busca
                score += count * (len(termo) / 2.0)
        scores.append((score, chunk))
        
    # Ordenação por score
    scores.sort(key=lambda x: x[0], reverse=True)
    
    # Retorna apenas blocos que contêm alguma relação útil
    melhores_trechos = [trecho for score, trecho in scores[:top_n] if score > 0]
    
    return melhores_trechos

def index(request):
    resposta = None
    
    if request.method == 'POST':
        pergunta = request.POST.get('pergunta')
        
        # 1. Validação de segurança de ambiente (OpenAI Key)
        if not os.environ.get("OPENAI_API_KEY"):
            resposta = (
                "Nota do Sistema: A chave de API (OPENAI_API_KEY) não foi detectada. "
                "Verifique as variáveis de ambiente do seu container ou servidor."
            )
            return render(request, 'index.html', {'resposta': resposta})
        
        # 2. Validação física do arquivo de base de conhecimento
        if not PDF_PATH.exists():
            resposta = "Nota do Sistema: O arquivo 'material.pdf' não foi encontrado na pasta 'dados'."
            return render(request, 'index.html', {'resposta': resposta})
            
        # 3. Extração e leitura de texto otimizada
        contexto_pdf_completo = extrair_texto_pdf_com_cache(PDF_PATH, TXT_CACHE_PATH)
        if not contexto_pdf_completo.strip():
            resposta = "Erro: Não foi possível ler o conteúdo do arquivo PDF ou ele está vazio."
            return render(request, 'index.html', {'resposta': resposta})
            
        try:
            # Resposta de fallback institucional oficial
            resposta_padrao_fallback = (
                "Esta pergunta não pôde ser respondida com base nos documentos científicos "
                "e manuais oficiais disponíveis atualmente no portal Palieduca. Por favor, "
                "reformule sua dúvida com foco em Cuidados Paliativos ou consulte nossa biblioteca."
            )

            # 4. Processamento RAG (Chunking)
            todos_os_chunks = dividir_em_chunks(contexto_pdf_completo)
            
            # 5. Filtragem de Relevância
            trechos_filtrados = buscar_trechos_relevantes(pergunta, todos_os_chunks, top_n=10)

            # Se a busca física local não retornou correspondência, aplica o fallback imediatamente
            if not trechos_filtrados:
                return render(request, 'index.html', {'resposta': resposta_padrao_fallback})

            contexto_filtrado = "\n---\n".join(trechos_filtrados)

            # 6. Inicialização e consulta ao Agente Inteligente Agno
            agent = Agent(
                model=OpenAIChat(id='gpt-4o-mini'),
                instructions=[
                    "Você é o Assistente Virtual do portal acadêmico Palieduca.",
                    "Sua tarefa é responder à pergunta utilizando unicamente o CONTEXTO extraído do documento fornecido abaixo.",
                    "Instruções de Escopo:",
                    "1. Responda de forma prestativa, direta e objetiva baseado no que o texto traz.",
                    "2. Se o usuário perguntar 'o que é' um termo e você tiver o material dele no contexto, explique amigavelmente do que se trata segundo os trechos disponíveis.",
                    "REGRA CRÍTICA DE RECUSA:",
                    f"Se o contexto abaixo não contiver a resposta para a dúvida, você DEVE responder EXATAMENTE com a seguinte frase padrão: '{resposta_padrao_fallback}'",
                    f"--- INÍCIO DO CONTEXTO DO DOCUMENTO ---\n{contexto_filtrado}\n--- FIM DO CONTEXTO ---"
                ]
            )
            
            # Obtendo a resposta do Agente de IA de forma segura
            response = agent.run(pergunta)
            resposta = response.content
            
        except Exception as e:
            resposta = f"Ocorreu um erro ao processar sua pergunta: {str(e)}"

    return render(request, 'index.html', {'resposta': resposta})