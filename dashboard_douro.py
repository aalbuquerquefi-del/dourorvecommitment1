import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

# ====================================================================
# CONFIGURAÇÃO DE PÁGINA E BRANDING (DOURO CAPITAL)
# ====================================================================
st.set_page_config(page_title="Douro Capital - Quant", layout="wide")

COR_AZUL_ACINZENTADO = "#1f2839" 
COR_BRANCO_GELO = "#f5f5ef"      
COR_CIANO_PROFUNDO = "#00677b"
COR_CIANO_ESCURO = "#4a5051"
COR_LARANJA_CLARO = "#b69d74"
COR_BRANCO = "#ffffff"

# CSS Avançado (Agora com os Popups/Tooltips customizados)
st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600&family=Playfair+Display:wght@500;600;700&display=swap');
        
        .stApp, .main {{ background-color: {COR_AZUL_ACINZENTADO}; }}
        
        h1, h2, h3, h4, h5, h6, .st-emotion-cache-10trblm {{
            font-family: 'Playfair Display', serif !important;
            color: {COR_BRANCO_GELO} !important;
            font-weight: 600 !important;
        }}
        
        p, div, span, label, th, td, li {{
            font-family: 'Montserrat', sans-serif !important;
            color: {COR_BRANCO_GELO} !important;
        }}
        
        section[data-testid="stSidebar"] {{
            background-color: {COR_AZUL_ACINZENTADO};
            border-right: 1px solid {COR_LARANJA_CLARO};
        }}
        
        .stTabs [data-baseweb="tab-list"] {{ gap: 10px; }}
        .stTabs [data-baseweb="tab"] {{
            height: 50px;
            background-color: {COR_AZUL_ACINZENTADO};
            border-radius: 6px 6px 0px 0px;
            padding: 10px 20px;
            border: 1px solid {COR_CIANO_ESCURO};
            border-bottom: none;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {COR_CIANO_PROFUNDO};
            border-bottom: 4px solid {COR_LARANJA_CLARO};
        }}
        
        /* ---------------------------------------------------
           TOOLTIPS PREMIUM (POPUPS CUSTOMIZADOS DA MARCA)
           --------------------------------------------------- */
        .custom-tooltip {{
            position: relative;
            display: inline-block;
            border-bottom: 1px dotted {COR_LARANJA_CLARO};
            cursor: pointer;
        }}
        .custom-tooltip .tooltiptext {{
            visibility: hidden;
            width: 260px;
            background-color: {COR_AZUL_ACINZENTADO};
            color: {COR_BRANCO_GELO};
            text-align: left;
            border: 1px solid {COR_LARANJA_CLARO};
            border-radius: 6px;
            padding: 12px;
            position: absolute;
            z-index: 9999;
            top: 150%;
            left: 50%;
            transform: translateX(-50%);
            opacity: 0;
            transition: opacity 0.3s;
            font-family: 'Montserrat', sans-serif !important;
            font-size: 13px !important;
            font-weight: 400 !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.5);
            line-height: 1.5;
        }}
        .custom-tooltip .tooltiptext::after {{
            content: "";
            position: absolute;
            bottom: 100%;
            left: 50%;
            margin-left: -6px;
            border-width: 6px;
            border-style: solid;
            border-color: transparent transparent {COR_LARANJA_CLARO} transparent;
        }}
        .custom-tooltip:hover .tooltiptext {{
            visibility: visible;
            opacity: 1;
        }}
        
        table {{ border-color: {COR_CIANO_ESCURO} !important; }}
    </style>
""", unsafe_allow_html=True)

# ====================================================================
# 1. CARREGAMENTO DOS DADOS
# ====================================================================
@st.cache_data
def carregar_dados():
    caminho = r"C:\Users\Arthur\Desktop\basefundosdacasa.xlsx"
    df_rv = pd.read_excel(caminho, sheet_name='RV', index_col='Data')
    df_mm = pd.read_excel(caminho, sheet_name='MM', index_col='Data')
    
    def limpar_pct(df):
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace('%', '').str.replace(',', '.').astype(float) / 100
        return df
    
    df_rv = limpar_pct(df_rv)
    df_mm = limpar_pct(df_mm)
    df_master = df_rv.join(df_mm[['DOUROCOMMITMENT', 'IHFA', 'IMAB', 'IRFM']], how='inner').dropna()
    return df_master

df = carregar_dados()

# ====================================================================
# 2. BARRA LATERAL (Logo e Filtros)
# ====================================================================
st.sidebar.markdown("<div style='margin-top: 40px;'></div>", unsafe_allow_html=True)

if os.path.exists("logo_douro.png"):
    st.sidebar.image("logo_douro.png", use_container_width=True)
else:
    st.sidebar.markdown(f"<h1 style='text-align: center; margin-bottom: 0px;'>DOURO<br><span style='font-family: Montserrat; font-size: 16px; font-weight: 300;'>CAPITAL</span></h1>", unsafe_allow_html=True)

st.sidebar.markdown("<br><hr style='margin-top: 0; border-color: #b69d74;'/>", unsafe_allow_html=True)

data_min = df.index.min().date()
data_max = df.index.max().date()

st.sidebar.markdown(f"<p style='font-weight: 600; color:{COR_LARANJA_CLARO} !important;'>CONTROLES DA ANÁLISE</p>", unsafe_allow_html=True)
data_inicio = st.sidebar.date_input("Data Inicial", data_min, min_value=data_min, max_value=data_max)
data_fim = st.sidebar.date_input("Data Final", data_max, min_value=data_min, max_value=data_max)
janela_movel = st.sidebar.slider("Janela Móvel (Dias Úteis)", min_value=21, max_value=252, value=126, step=21)

df_filtrado = df.loc[(df.index.date >= data_inicio) & (df.index.date <= data_fim)].copy()

# ====================================================================
# FUNÇÕES MATEMÁTICAS E GRÁFICAS
# ====================================================================
def calcular_beta_movel(y, x, window):
    cov = y.rolling(window=window).cov(x)
    var = x.rolling(window=window).var()
    return cov / var

def rodar_regressao(y, X):
    X = sm.add_constant(X)
    modelo = sm.OLS(y, X).fit()
    
    def get_stars(p):
        if p < 0.001: return '***'
        elif p < 0.01: return '**'
        elif p < 0.05: return '*'
        elif p < 0.1: return '.'
        else: return ''
        
    estrelas = modelo.pvalues.apply(get_stars)
    
    coefs = [f"{c:.4f}{s}" for c, s in zip(modelo.params, estrelas)]
    erros = [f"({e:.4f})" for e in modelo.bse]
    p_vals = ["< 0.0001" if p < 0.0001 else f"{p:.4f}" for p in modelo.pvalues]
    
    df_res = pd.DataFrame({
        "Coeficientes": coefs,
        "Erro Padrão": erros,
        "Valor-p": p_vals
    }, index=X.columns)
    
    return modelo, df_res

def gerar_equacao_latex(modelo, nome_y):
    """Gera uma equação em linha única para ficar ao lado do título."""
    parametros = modelo.params
    alpha = parametros['const']
    equacao = f"\\text{{{nome_y}}} = {alpha:.4f}"
    for variavel, coef in parametros.items():
        if variavel != 'const':
            sinal = "+" if coef >= 0 else "-"
            var_limpa = variavel.replace('Excesso_', '')
            equacao += f" {sinal} {abs(coef):.2f}\\text{{{var_limpa}}}"
    equacao += " + \\epsilon"
    return equacao

def plotar_matriz_correlacao(df_corr):
    fig = px.imshow(
        df_corr, 
        text_auto=".2f", 
        color_continuous_scale=[[0, COR_AZUL_ACINZENTADO], [0.5, COR_CIANO_PROFUNDO], [1, COR_LARANJA_CLARO]],
        aspect="auto"
    )
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COR_BRANCO_GELO),
        coloraxis_showscale=False
    )
    return fig

LAYOUT_GRAFICOS = dict(
    height=400, hovermode="x unified", 
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color=COR_BRANCO_GELO),
    xaxis=dict(showgrid=True, gridcolor=COR_CIANO_ESCURO), yaxis=dict(showgrid=True, gridcolor=COR_CIANO_ESCURO),
    xaxis2=dict(showgrid=True, gridcolor=COR_CIANO_ESCURO), yaxis2=dict(showgrid=True, gridcolor=COR_CIANO_ESCURO)
)

# ====================================================================
# FUNÇÕES DE RENDERIZAÇÃO HTML (TABELA E CARDS COM TOOLTIPS)
# ====================================================================
def gerar_tabela_html(df):
    """Gera uma tabela 100% HTML customizada, sem recuos que quebram o markdown."""
    html = f"<div style='overflow-x: auto;'><table style='width: 100%; border-collapse: collapse; text-align: left; color: {COR_BRANCO_GELO}; font-size: 14px; border: 1px solid {COR_CIANO_ESCURO};'><thead><tr style='border-bottom: 2px solid {COR_CIANO_ESCURO}; background-color: rgba(74, 80, 81, 0.2);'><th style='padding: 12px 15px;'>Variável</th><th style='padding: 12px 15px;'><span class='custom-tooltip'>Coeficientes<span class='tooltiptext'>Mede a sensibilidade (Beta) ou prêmio (Alfa) do fundo em relação ao indexador. Ex: Beta 1.2 significa que se o mercado sobe 1%, o fundo tende a subir 1.2%.</span></span></th><th style='padding: 12px 15px;'><span class='custom-tooltip'>Erro Padrão<span class='tooltiptext'>Margem de erro ou incerteza da estimativa. Quanto menor for este número, mais confiável e precisa é a leitura do Coeficiente.</span></span></th><th style='padding: 12px 15px;'><span class='custom-tooltip'>Valor-p<span class='tooltiptext'>Probabilidade do impacto ser apenas uma 'coincidência'. Valores abaixo de 0.05 provam estatisticamente que o indexador realmente afeta o fundo.</span></span></th></tr></thead><tbody>"
    
    for idx, row in df.iterrows():
        html += f"<tr style='border-bottom: 1px solid rgba(74, 80, 81, 0.3);'><td style='padding: 12px 15px; font-weight: 600;'>{idx}</td><td style='padding: 12px 15px;'>{row['Coeficientes']}</td><td style='padding: 12px 15px;'>{row['Erro Padrão']}</td><td style='padding: 12px 15px;'>{row['Valor-p']}</td></tr>"
        
    html += "</tbody></table></div>"
    return html

def gerar_card_diagnostico(modelo):
    """Gera um Card HTML customizado com R² e Durbin-Watson e Tooltips integrados, sem quebras de linha que afetem o markdown."""
    dw_stat = durbin_watson(modelo.resid)
    
    if dw_stat < 1.5:
        status_dw = "Autocorrelação Positiva"
    elif dw_stat > 2.5:
        status_dw = "Autocorrelação Negativa"
    else:
        status_dw = "Resíduos Independentes"
        
    dica_r2 = "Proporção da variância total da variável dependente que é explicada pelo modelo de regressão linear."
    dica_dw = "Mede se os retornos passados influenciam os futuros. Valores entre 1.5 e 2.5 indicam que os retornos são independentes, provando a qualidade da regressão."

    html = f"""<div style='border: 1px solid {COR_CIANO_ESCURO}; padding: 20px; border-radius: 8px; background-color: rgba(74, 80, 81, 0.2); height: 100%;'><h4 style='color: {COR_LARANJA_CLARO}; margin-top: 0; margin-bottom: 15px;'>Estatísticas de validação</h4><p style='margin-bottom: 5px;'><span class='custom-tooltip'><b>Poder Explicativo (R²):</b><span class='tooltiptext'>{dica_r2}</span></span> <span style='font-size: 18px;'>{modelo.rsquared:.4f}</span></p><p style='margin-bottom: 5px; margin-top: 15px;'><span class='custom-tooltip'><b>Durbin-Watson:</b><span class='tooltiptext'>{dica_dw}</span></span> <span style='font-size: 18px;'>{dw_stat:.2f}</span></p><p style='font-size: 13px; color: #a0aab5; margin-top: 10px;'><i>{status_dw}</i></p></div>"""
    return html

# ====================================================================
# 3. INTERFACE PRINCIPAL (ABAS)
# ====================================================================
st.markdown("<h1 style='margin-bottom: 30px; text-align: center; border-bottom: 1px solid #b69d74; padding-bottom: 15px;'>Acompanhamento dos fundos da casa</h1>", unsafe_allow_html=True)

aba_rv, aba_mm = st.tabs(["DOURO RV", "DOURO COMMITMENT"])

# --------------------------------------------------------------------
# ABA 1: DOURO RV
# --------------------------------------------------------------------
with aba_rv:
    st.markdown("<br>", unsafe_allow_html=True)
    y_rv = df_filtrado['DOURORV'] - df_filtrado['CDI']
    X_rv = df_filtrado[['IBOV', 'DIVO11', 'SMAL11', 'IMAB', 'IVV']].sub(df_filtrado['CDI'], axis=0)
    
    # 1. Roda a matemática primeiro
    modelo_rv, tabela_rv = rodar_regressao(y_rv, X_rv)
    
    # 2. Cabeçalho dividido: Título (esquerda) e Equação (direita)
    col_titulo_rv, col_eq_rv = st.columns([1, 2])
    with col_titulo_rv:
        st.markdown(f"<h3 style='color: {COR_LARANJA_CLARO} !important; margin-top: 15px;'>Estatísticas base do modelo</h3>", unsafe_allow_html=True)
    with col_eq_rv:
        eq_latex_rv = gerar_equacao_latex(modelo_rv, "RV")
        st.latex(eq_latex_rv)
    
    # 3. As caixas de baixo continuam nos mesmos lugares
    col_tab_rv, col_diag_rv = st.columns([3, 1], gap="large")
    
    with col_tab_rv:
        st.markdown(gerar_tabela_html(tabela_rv), unsafe_allow_html=True)
        
    with col_diag_rv:
        st.markdown(gerar_card_diagnostico(modelo_rv), unsafe_allow_html=True)

    st.markdown("<hr style='border-color: #4a5051;'>", unsafe_allow_html=True)

    st.markdown(f"<h3 style='color: {COR_LARANJA_CLARO} !important;'>Dinâmica de Risco (Janela Móvel)</h3>", unsafe_allow_html=True)
    
    opcoes_bench_rv = ['IBOV', 'DIVO11', 'SMAL11', 'IMAB', 'IVV']
    bench_selecionado_rv = st.selectbox("Selecione o indexador para comparar o Beta e a Correlação:", opcoes_bench_rv, key='select_rv')
    
    df_filtrado['Beta_Movel_RV'] = calcular_beta_movel(df_filtrado['DOURORV'], df_filtrado[bench_selecionado_rv], janela_movel)
    df_filtrado['Corr_Movel_RV'] = df_filtrado['DOURORV'].rolling(janela_movel).corr(df_filtrado[bench_selecionado_rv])
    
    # Calculando Mediana e Desvio Padrão Históricos
    beta_med_rv = df_filtrado['Beta_Movel_RV'].median()
    beta_std_rv = df_filtrado['Beta_Movel_RV'].std()
    corr_med_rv = df_filtrado['Corr_Movel_RV'].median()
    corr_std_rv = df_filtrado['Corr_Movel_RV'].std()
    
    fig_rv = make_subplots(rows=1, cols=2, subplot_titles=(f"Exposição Direcional (Beta vs {bench_selecionado_rv})", f"Correlação vs {bench_selecionado_rv}"))
    
    # Gráficos principais
    fig_rv.add_trace(go.Scatter(x=df_filtrado.index, y=df_filtrado['Beta_Movel_RV'], name=f"Beta RV", line=dict(color=COR_BRANCO_GELO, width=2.5)), row=1, col=1)
    fig_rv.add_trace(go.Scatter(x=df_filtrado.index, y=df_filtrado['Corr_Movel_RV'], name=f"Correlação RV", line=dict(color=COR_LARANJA_CLARO, width=2.5)), row=1, col=2)
    
    # Adicionando Linhas de Referência (Mediana e Bandas de Desvio Padrão) - Gráfico 1 (Beta)
    fig_rv.add_hline(y=beta_med_rv, line_dash="dash", line_color=COR_CIANO_ESCURO, line_width=1.5, annotation_text="Mediana", annotation_font_color=COR_CIANO_ESCURO, row=1, col=1)
    fig_rv.add_hline(y=beta_med_rv + beta_std_rv, line_dash="dot", line_color="rgba(182, 157, 116, 0.5)", annotation_text="+1 DP", annotation_font_color="rgba(182, 157, 116, 0.8)", row=1, col=1)
    fig_rv.add_hline(y=beta_med_rv - beta_std_rv, line_dash="dot", line_color="rgba(182, 157, 116, 0.5)", annotation_text="-1 DP", annotation_font_color="rgba(182, 157, 116, 0.8)", row=1, col=1)

    # Adicionando Linhas de Referência (Mediana e Bandas de Desvio Padrão) - Gráfico 2 (Correlação)
    fig_rv.add_hline(y=corr_med_rv, line_dash="dash", line_color=COR_CIANO_ESCURO, line_width=1.5, annotation_text="Mediana", annotation_font_color=COR_CIANO_ESCURO, row=1, col=2)
    fig_rv.add_hline(y=corr_med_rv + corr_std_rv, line_dash="dot", line_color="rgba(245, 245, 239, 0.4)", annotation_text="+1 DP", annotation_font_color="rgba(245, 245, 239, 0.6)", row=1, col=2)
    fig_rv.add_hline(y=corr_med_rv - corr_std_rv, line_dash="dot", line_color="rgba(245, 245, 239, 0.4)", annotation_text="-1 DP", annotation_font_color="rgba(245, 245, 239, 0.6)", row=1, col=2)

    fig_rv.update_layout(**LAYOUT_GRAFICOS)
    st.plotly_chart(fig_rv, width="stretch")

# --------------------------------------------------------------------
# ABA 2: DOURO COMMITMENT (MM)
# --------------------------------------------------------------------
with aba_mm:
    st.markdown("<br>", unsafe_allow_html=True)
    y_mm = df_filtrado['DOUROCOMMITMENT'] - df_filtrado['CDI']
    X_mm = df_filtrado[['IHFA', 'IBOV', 'IMAB', 'IRFM', 'IVV']].sub(df_filtrado['CDI'], axis=0)
    
    # 1. Roda a matemática primeiro
    modelo_mm, tabela_mm = rodar_regressao(y_mm, X_mm)
    
    # 2. Cabeçalho dividido: Título (esquerda) e Equação (direita)
    col_titulo_mm, col_eq_mm = st.columns([1, 2])
    with col_titulo_mm:
        st.markdown(f"<h3 style='color: {COR_LARANJA_CLARO} !important; margin-top: 15px;'>Estatísticas base do modelo</h3>", unsafe_allow_html=True)
    with col_eq_mm:
        eq_latex_mm = gerar_equacao_latex(modelo_mm, "MM")
        st.latex(eq_latex_mm)
    
    # 3. As caixas de baixo continuam nos mesmos lugares
    col_tab_mm, col_diag_mm = st.columns([3, 1], gap="large")
    
    with col_tab_mm:
        st.markdown(gerar_tabela_html(tabela_mm), unsafe_allow_html=True)
        st.markdown(f"<p style='font-size: 13px; color: {COR_BRANCO_GELO}; margin-top: 10px;'><i>Significância estatística: *** p<0,001; ** p<0,01; * p<0,05; . p<0,1</i></p>", unsafe_allow_html=True)

    with col_diag_mm:
        st.markdown(gerar_card_diagnostico(modelo_mm), unsafe_allow_html=True)

    st.markdown("<hr style='border-color: #4a5051;'>", unsafe_allow_html=True)

    st.markdown(f"<h3 style='color: {COR_LARANJA_CLARO} !important;'>Dinâmica de Risco (Janela Móvel)</h3>", unsafe_allow_html=True)
    
    opcoes_bench_mm = ['IHFA', 'IBOV', 'IMAB', 'IRFM', 'IVV']
    bench_selecionado_mm = st.selectbox("Selecione o indexador para comparar o Beta e a Correlação:", opcoes_bench_mm, key='select_mm')

    df_filtrado['Beta_Movel_MM'] = calcular_beta_movel(df_filtrado['DOUROCOMMITMENT'], df_filtrado[bench_selecionado_mm], janela_movel)
    df_filtrado['Corr_Movel_MM'] = df_filtrado['DOUROCOMMITMENT'].rolling(janela_movel).corr(df_filtrado[bench_selecionado_mm])
    
    # Calculando Mediana e Desvio Padrão Históricos
    beta_med_mm = df_filtrado['Beta_Movel_MM'].median()
    beta_std_mm = df_filtrado['Beta_Movel_MM'].std()
    corr_med_mm = df_filtrado['Corr_Movel_MM'].median()
    corr_std_mm = df_filtrado['Corr_Movel_MM'].std()

    fig_mm = make_subplots(rows=1, cols=2, subplot_titles=(f"Exposição à Indústria (Beta vs {bench_selecionado_mm})", f"Correlação vs {bench_selecionado_mm}"))
    
    # Gráficos principais
    fig_mm.add_trace(go.Scatter(x=df_filtrado.index, y=df_filtrado['Beta_Movel_MM'], name=f"Beta MM", line=dict(color=COR_BRANCO_GELO, width=2.5)), row=1, col=1)
    fig_mm.add_trace(go.Scatter(x=df_filtrado.index, y=df_filtrado['Corr_Movel_MM'], name=f"Correlação MM", line=dict(color=COR_LARANJA_CLARO, width=2.5)), row=1, col=2)
    
    # Adicionando Linhas de Referência (Mediana e Bandas de Desvio Padrão) - Gráfico 1 (Beta)
    fig_mm.add_hline(y=beta_med_mm, line_dash="dash", line_color=COR_CIANO_ESCURO, line_width=1.5, annotation_text="Mediana", annotation_font_color=COR_CIANO_ESCURO, row=1, col=1)
    fig_mm.add_hline(y=beta_med_mm + beta_std_mm, line_dash="dot", line_color="rgba(182, 157, 116, 0.5)", annotation_text="+1 DP", annotation_font_color="rgba(182, 157, 116, 0.8)", row=1, col=1)
    fig_mm.add_hline(y=beta_med_mm - beta_std_mm, line_dash="dot", line_color="rgba(182, 157, 116, 0.5)", annotation_text="-1 DP", annotation_font_color="rgba(182, 157, 116, 0.8)", row=1, col=1)

    # Adicionando Linhas de Referência (Mediana e Bandas de Desvio Padrão) - Gráfico 2 (Correlação)
    fig_mm.add_hline(y=corr_med_mm, line_dash="dash", line_color=COR_CIANO_ESCURO, line_width=1.5, annotation_text="Mediana", annotation_font_color=COR_CIANO_ESCURO, row=1, col=2)
    fig_mm.add_hline(y=corr_med_mm + corr_std_mm, line_dash="dot", line_color="rgba(245, 245, 239, 0.4)", annotation_text="+1 DP", annotation_font_color="rgba(245, 245, 239, 0.6)", row=1, col=2)
    fig_mm.add_hline(y=corr_med_mm - corr_std_mm, line_dash="dot", line_color="rgba(245, 245, 239, 0.4)", annotation_text="-1 DP", annotation_font_color="rgba(245, 245, 239, 0.6)", row=1, col=2)

    fig_mm.update_layout(**LAYOUT_GRAFICOS)
    st.plotly_chart(fig_mm, width="stretch")