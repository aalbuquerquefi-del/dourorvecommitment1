import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ====================================================================
# FUNÇÕES AUXILIARES PARA FORMATOS ACADÊMICOS
# ====================================================================
def get_estrelas(p_valor):
    """Retorna as estrelas de significância baseadas no p-valor."""
    if p_valor < 0.001: return '***'
    elif p_valor < 0.01: return '**'
    elif p_valor < 0.05: return '*'
    elif p_valor < 0.1: return '.'
    else: return ''

def tabela_regressao_academica(modelo, nome_modelo):
    """Imprime os resultados da regressão no padrão acadêmico com erros padrão entre parênteses."""
    params = modelo.params
    pvalues = modelo.pvalues
    bse = modelo.bse
    
    print(f"\nTabela: Resultados da Regressão - {nome_modelo}")
    print("=" * 45)
    print(f"{'Variável':<18} | {'Coeficiente (Erro Padrão)':<25}")
    print("-" * 45)
    
    for var in params.index:
        coef = params[var]
        p = pvalues[var]
        se = bse[var]
        estrelas = get_estrelas(p)
        
        # Formata a variável para remover o nome "Excesso_" para ficar mais limpo
        var_limpa = var.replace('Excesso_', '') if var != 'const' else 'Alpha (const)'
        
        print(f"{var_limpa:<18} | {coef:>8.4f}{estrelas}")
        print(f"{'':<18} | ({se:>8.4f})")
    
    print("-" * 45)
    print(f"R²: {modelo.rsquared:.4f}")
    print(f"Observações: {int(modelo.nobs)}")
    print("Significância estatística: *** p<0.001; ** p<0.01; * p<0.05; . p<0.1")
    print("=" * 45)

# ====================================================================
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ====================================================================
caminho_arquivo = r"C:\Users\Arthur\Desktop\basefundosdacasa.xlsx"

try:
    df_rv = pd.read_excel(caminho_arquivo, sheet_name='RV', index_col='Data')
    df_mm = pd.read_excel(caminho_arquivo, sheet_name='MM', index_col='Data')
except FileNotFoundError:
    print(f"Erro: Arquivo não encontrado no caminho {caminho_arquivo}")
    exit()

def limpar_porcentagens(df):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace('%', '').str.replace(',', '.').astype(float) / 100
    return df

df_rv = limpar_porcentagens(df_rv)
df_mm = limpar_porcentagens(df_mm)

# Mesclando as duas abas usando as datas como âncora para alinhar tudo perfeitamente
colunas_mm_para_trazer = ['DOUROCOMMITMENT', 'IHFA', 'IMAB', 'IRFM']
df_master = df_rv.join(df_mm[colunas_mm_para_trazer], how='inner').dropna()

# ====================================================================
# 2. TABELA DE ESTATÍSTICAS DESCRITIVAS GERAIS
# ====================================================================
print("\n" + "="*80)
print(" ESTATÍSTICAS DESCRITIVAS DAS VARIÁVEIS DO ESTUDO (Em %)")
print("="*80)

# Multiplicamos por 100 para visualizar as rentabilidades na escala percentual (ex: 1.11, 5.82)
colunas_analise = ['DOURORV', 'DOUROCOMMITMENT', 'IBOV', 'IHFA', 'DIVO11', 'SMAL11', 'IMAB', 'IRFM', 'CDI']
df_descritiva = df_master[colunas_analise] * 100

# Calculando Média, Mediana (50%), Desvio Padrão, Min e Max
tabela_desc = df_descritiva.describe(percentiles=[0.5]).T
tabela_desc = tabela_desc[['mean', '50%', 'std', 'min', 'max']]
tabela_desc.columns = ['Média', 'Mediana', 'Desvio padrão', 'Mínimos', 'Máximos']

# Formatando a exibição para 2 casas decimais
pd.set_option('display.float_format', '{:.2f}'.format)
print(tabela_desc)


# ====================================================================
# 3. ESTUDO DO FUNDO: DOURO RV (Com IMAB)
# ====================================================================
df_master['Excesso_DOURORV'] = df_master['DOURORV'] - df_master['CDI']
df_master['Excesso_IBOV'] = df_master['IBOV'] - df_master['CDI']
df_master['Excesso_DIVO11'] = df_master['DIVO11'] - df_master['CDI']
df_master['Excesso_SMAL11'] = df_master['SMAL11'] - df_master['CDI']
df_master['Excesso_IMAB'] = df_master['IMAB'] - df_master['CDI'] # IMAB Adicionado

Y_rv = df_master['Excesso_DOURORV']
X_rv = df_master[['Excesso_IBOV', 'Excesso_DIVO11', 'Excesso_SMAL11', 'Excesso_IMAB']] # IMAB na Regressão
X_rv = sm.add_constant(X_rv)

modelo_rv = sm.OLS(Y_rv, X_rv).fit()
tabela_regressao_academica(modelo_rv, "DOURO RV vs Mercado + IMAB")


# ====================================================================
# 4. ESTUDO DO FUNDO: DOURO COMMITMENT (MM)
# ====================================================================
df_master['Excesso_DOUROCOMMITMENT'] = df_master['DOUROCOMMITMENT'] - df_master['CDI']
df_master['Excesso_IHFA'] = df_master['IHFA'] - df_master['CDI']
df_master['Excesso_IRFM'] = df_master['IRFM'] - df_master['CDI']

Y_mm = df_master['Excesso_DOUROCOMMITMENT']
X_mm = df_master[['Excesso_IHFA', 'Excesso_IBOV', 'Excesso_IMAB', 'Excesso_IRFM']]
X_mm = sm.add_constant(X_mm)

modelo_mm = sm.OLS(Y_mm, X_mm).fit()
tabela_regressao_academica(modelo_mm, "DOURO COMMITMENT vs IHFA + Fatores")

# Resetando a formatação do Pandas para não afetar outras execuções
pd.reset_option('display.float_format')