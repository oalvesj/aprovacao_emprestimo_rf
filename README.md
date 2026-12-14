# Aprovacao de Emprestimo com Random Forest

Modelo de classificacao supervisionada para prever a aprovacao de emprestimos, usando o algoritmo Random Forest sobre dados sinteticos realistas de risco de credito. O objetivo e classificar a variavel-alvo `loan_status` (1 = aprovado, 0 = rejeitado) a partir de 13 variaveis pessoais, profissionais e financeiras. Feito em Python com scikit-learn.

## Dataset

Loan Approval Classification Data (Kaggle), com 45.000 registros e 14 variaveis. Dados sinteticos baseados em um conjunto original de risco de credito, ampliado com variaveis ligadas ao risco financeiro. A base e desbalanceada: cerca de 78% dos emprestimos foram rejeitados e 22% aprovados, e nao possui valores ausentes.

Variaveis preditoras: idade, genero, escolaridade, renda anual, experiencia profissional, situacao habitacional, valor e finalidade do emprestimo, taxa de juros, percentual do emprestimo sobre a renda, tempo de historico de credito, pontuacao de credito e registro de inadimplencia anterior.

## Etapas

- Analise exploratoria: distribuicao do alvo, checagem de nulos e relacao das variaveis categoricas com a aprovacao
- Pre-processamento: codificacao das binarias (0/1), ordinal para escolaridade e one-hot para moradia e finalidade
- Separacao treino/teste (80/20) com estratificacao pelo alvo
- Treinamento do Random Forest (200 arvores)
- Avaliacao com acuracia, precisao, recall, F1, ROC AUC, relatorio de classificacao e matriz de confusao
- Analise da importancia das variaveis

## Resultados

| Metrica | Valor |
| --- | --- |
| Accuracy | 0,930 |
| Precision (aprovado) | 0,896 |
| Recall (aprovado) | 0,774 |
| F1-score (aprovado) | 0,831 |
| ROC AUC | 0,976 |

Como a base e desbalanceada, a avaliacao vai alem da acuracia. O modelo tem alta precisao para a classe aprovado (quando preve aprovacao, acerta na grande maioria) e um bom recall, recuperando a maior parte dos emprestimos realmente aprovados. As variaveis mais determinantes foram o historico de inadimplencia anterior, o percentual do emprestimo em relacao a renda, a taxa de juros e a renda anual, o que esta alinhado com os criterios reais de analise de credito.

## Tecnologias

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- Jupyter Notebook

## Como rodar

1. Instale as dependencias:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

2. Abra o notebook `aprovacao_emprestimo_rf.ipynb`, selecione o kernel Python e execute todas as celulas. O arquivo `loan_data.csv` precisa estar na mesma pasta.
