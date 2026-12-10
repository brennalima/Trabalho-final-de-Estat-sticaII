import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency

# 1. Carregar a base de dados
dados = pd.read_csv('WLD_2024_FINDEX_v02_M_CSV (1)/findex_microdata_2025_labelled_update112425.csv')

# 2. Filtrar somente o Brasil
dados['economycode'] = dados['economycode'].astype('string[python]')

dados_brasil = dados[dados['economycode'] == 'BRA'].copy()

# 3. Conferir o resultado
print(dados_brasil.head())
print(dados_brasil.shape)

# 4. Verificar a distribuição das idades
print(dados_brasil['age'].value_counts(dropna=False).sort_index())

# 5. Manter somente participantes com 18 anos ou mais
dados_brasil = dados_brasil[dados_brasil['age'] >= 18].copy()

# Conferir a quantidade de participantes
print(dados_brasil.shape)

# 6. Criar as faixas etárias
dados_brasil['faixa_etaria'] = pd.cut(
    dados_brasil['age'],
    bins=[17, 29, 44, 59, float('inf')],
    labels=['18 a 29 anos', '30 a 44 anos', '45 a 59 anos', '60 anos ou mais']
)

# 7. Contar participantes por faixa etária
print(dados_brasil['faixa_etaria'].value_counts().sort_index())

# 8. Verificar a distribuição dos quintis de renda
print(dados_brasil['inc_q'].value_counts(dropna=False).sort_index())

# 9. Verificar o uso do cartão de crédito
print("Uso do cartão:")
print(dados_brasil['fin22g'].value_counts(dropna=False).sort_index())

# 10. Verificar o pagamento integral da fatura
print("Pagamento integral:")
print(dados_brasil['fin22h'].value_counts(dropna=False).sort_index())

# 11. Selecionar participantes que utilizaram cartão
amostra = dados_brasil[
    (dados_brasil['fin22g'] == 1) &
    (dados_brasil['fin22h'].isin([1, 2]))
].copy()

# 12. Criar a variável de interesse
# 0 = Pagou integralmente
# 1 = Não pagou integralmente
amostra['nao_pagou_integralmente'] = (
    amostra['fin22h'] == 2
).astype(int)

# Agrupar as faixas etárias
amostra['grupo_idade'] = amostra['faixa_etaria'].apply(
    lambda x: '18 a 29 anos' if x == '18 a 29 anos'
    else '30 anos ou mais'
)

#Comparar os grupos etários
tabela_jovens = pd.crosstab(
    amostra['grupo_idade'],
    amostra['nao_pagou_integralmente']
)

# Teste qui-quadrado: jovens x demais adultos
from scipy.stats import chi2_contingency

qui2_jovens, p_jovens, gl_jovens, esperadas_jovens = (
    chi2_contingency(tabela_jovens)
)

print("\nTESTE QUI-QUADRADO - JOVENS X DEMAIS ADULTOS")
print("Estatística qui-quadrado:", qui2_jovens)
print("Valor-p:", p_jovens)
print("Graus de liberdade:", gl_jovens)
print("Frequências esperadas:")
print(esperadas_jovens)

print("\nTabela de frequência:")
print(tabela_jovens)

print("\nProporções por grupo (%):")
print(
    pd.crosstab(
        amostra['grupo_idade'],
        amostra['nao_pagou_integralmente'],
        normalize='index'
    ) * 100
)

# 13. Conferir a amostra final
print("Quantidade de participantes:", amostra.shape[0])

print("\nComportamento de pagamento:")
print(amostra['nao_pagou_integralmente'].value_counts().sort_index())

# 14. Distribuição das faixas etárias na amostra final
print(amostra['faixa_etaria'].value_counts().sort_index())

# 15. Distribuição dos quintis de renda na amostra final
print(amostra['inc_q'].value_counts().sort_index())

# 16. Cruzar faixa etária e comportamento de pagamento
tabela_idade = pd.crosstab(
    amostra['faixa_etaria'],
    amostra['nao_pagou_integralmente']
)

print(tabela_idade)

# 17. Calcular os percentuais por faixa etária
percentual_idade = pd.crosstab(
    amostra['faixa_etaria'],
    amostra['nao_pagou_integralmente'],
    normalize='index'
) * 100

print(percentual_idade.round(2))

# 18. Cruzar quintil de renda e comportamento de pagamento
tabela_renda = pd.crosstab(
    amostra['inc_q'],
    amostra['nao_pagou_integralmente']
)

print(tabela_renda)

# 19. Calcular os percentuais por quintil de renda
percentual_renda = pd.crosstab(
    amostra['inc_q'],
    amostra['nao_pagou_integralmente'],
    normalize='index'
) * 100

print(percentual_renda.round(2))

from scipy.stats import chi2_contingency

# Teste qui-quadrado: renda e comportamento de pagamento
resultado_renda = chi2_contingency(tabela_renda)

print("\nTeste qui-quadrado - Renda")
print("Estatística qui-quadrado:", resultado_renda.statistic)
print("Valor-p:", resultado_renda.pvalue)
print("Graus de liberdade:", resultado_renda.dof)

print("\nFrequências esperadas:")
print(resultado_renda.expected_freq.round(2))

# Teste qui-quadrado: faixa etária e comportamento de pagamento
resultado_idade = chi2_contingency(tabela_idade)

print("\nTeste qui-quadrado - Idade")
print("Estatística qui-quadrado:", resultado_idade.statistic)
print("Valor-p:", resultado_idade.pvalue)
print("Graus de liberdade:", resultado_idade.dof)

print("\nFrequências esperadas:")
print(resultado_idade.expected_freq.round(2))

# Verificar os pesos amostrais
print("\nResumo dos pesos amostrais:")
print(amostra['wgt'].describe())

print("\nValores ausentes:")
print(amostra['wgt'].isna().sum())

# Proporção ponderada de pagamento integral

peso_total = amostra['wgt'].sum()

proporcao_ponderada = (
    amostra.groupby('nao_pagou_integralmente')['wgt'].sum()
    / peso_total
) * 100

print("\nProporção ponderada de pagamento:")
print(proporcao_ponderada.round(2))

# Proporção ponderada por quintil de renda

tabela_renda_ponderada = pd.crosstab(
    amostra['inc_q'],
    amostra['nao_pagou_integralmente'],
    values=amostra['wgt'],
    aggfunc='sum',
    normalize='index'
) * 100

print("\nProporção ponderada por renda:")
print(tabela_renda_ponderada.round(2))

# Proporção ponderada por faixa etária

tabela_idade_ponderada = pd.crosstab(
    amostra['faixa_etaria'],
    amostra['nao_pagou_integralmente'],
    values=amostra['wgt'],
    aggfunc='sum',
    normalize='index'
) * 100

print("\nProporção ponderada por faixa etária:")
print(tabela_idade_ponderada.round(2))

# Proporção ponderada: jovens x demais adultos

tabela_grupo_ponderada = pd.crosstab(
    amostra['grupo_idade'],
    amostra['nao_pagou_integralmente'],
    values=amostra['wgt'],
    aggfunc='sum',
    normalize='index'
) * 100

print("\nPROPORÇÃO PONDERADA - JOVENS X DEMAIS ADULTOS")
print(tabela_grupo_ponderada.round(2))


# Criar variável indicadora para jovens de 18 a 29 anos

amostra['jovem_18_29'] = (
    amostra['grupo_idade'] == '18 a 29 anos'
).astype(int)

# Preparar variável explicativa
X_jovens = sm.add_constant(
    amostra[['jovem_18_29']].astype(float)
)

# Regressão ponderada
modelo_jovens_wls = sm.WLS(
    amostra['nao_pagou_integralmente'],
    X_jovens,
    weights=amostra['wgt']
).fit(cov_type='HC3')

print("\nREGRESSÃO PONDERADA - JOVENS X DEMAIS ADULTOS")
print(modelo_jovens_wls.summary())

  
# ==========================================
# CONSOLIDAÇÃO DOS RESULTADOS
# ==========================================

# 1. Resultado geral
resumo_geral = pd.DataFrame({
    'Indicador': ['Pagou integralmente', 'Não pagou integralmente'],
    'Sem ponderação': [
        (amostra['nao_pagou_integralmente'] == 0).mean() * 100,
        (amostra['nao_pagou_integralmente'] == 1).mean() * 100
    ],
    'Com ponderação': [
        (amostra.loc[amostra['nao_pagou_integralmente'] == 0, 'wgt'].sum()
         / amostra['wgt'].sum()) * 100,

        (amostra.loc[amostra['nao_pagou_integralmente'] == 1, 'wgt'].sum()
         / amostra['wgt'].sum()) * 100
    ]
})

print("\nRESULTADO GERAL")
print(resumo_geral.round(2).to_string(index=False))


# 2. Resultado por faixa etária
percentual_idade_simples = pd.crosstab(
    amostra['faixa_etaria'],
    amostra['nao_pagou_integralmente'],
    normalize='index'
) * 100

resumo_idade = pd.DataFrame({
    'Sem ponderação': percentual_idade_simples[1],
    'Com ponderação': tabela_idade_ponderada[1]
})

print("\nRESULTADO POR FAIXA ETÁRIA")
print(resumo_idade.round(2))


# 3. Resultado por quintil de renda
percentual_renda_simples = pd.crosstab(
    amostra['inc_q'],
    amostra['nao_pagou_integralmente'],
    normalize='index'
) * 100

resumo_renda = pd.DataFrame({
    'Sem ponderação': percentual_renda_simples[1],
    'Com ponderação': tabela_renda_ponderada[1]
})

print("\nRESULTADO POR QUINTIL DE RENDA")
print(resumo_renda.round(2))

# ==========================================
# REGRESSÃO - PREPARAÇÃO DAS VARIÁVEIS
# ==========================================

# Transformar faixa etária em variável categórica
amostra['faixa_etaria'] = pd.Categorical(
    amostra['faixa_etaria'],
    categories=[
        '18 a 29 anos',
        '30 a 44 anos',
        '45 a 59 anos',
        '60 anos ou mais'
    ]
)

# Transformar quintil de renda em variável categórica
amostra['inc_q'] = pd.Categorical(
    amostra['inc_q'],
    categories=[1, 2, 3, 4, 5]
)

print("\nVerificação das variáveis:")
print(amostra[['faixa_etaria', 'inc_q',
               'nao_pagou_integralmente']].head())


# ==========================================
# REGRESSÃO LINEAR DE PROBABILIDADE (OLS)
# ==========================================

# Criar variáveis indicadoras (dummies)
variaveis_explicativas = pd.get_dummies(
    amostra[['faixa_etaria', 'inc_q']],
    columns=['faixa_etaria', 'inc_q'],
    drop_first=True,
    dtype=float
)

# Adicionar constante ao modelo
X = sm.add_constant(variaveis_explicativas)

# Definir a variável dependente
y = amostra['nao_pagou_integralmente']

# Estimar a regressão com erros-padrão robustos
modelo = sm.OLS(y, X).fit(cov_type='HC3')

# Exibir os resultados
print("\nRESULTADO DA REGRESSÃO:")
print(modelo.summary())

# ==========================================
# REGRESSÃO PONDERADA (WLS)
# ==========================================

modelo_ponderado = sm.WLS(
    y,
    X,
    weights=amostra['wgt']
).fit(cov_type='HC3')

print("\nRESULTADO DA REGRESSÃO PONDERADA:")
print(modelo_ponderado.summary())