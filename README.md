# 💳 Detecção de Fraude em Cartão de Crédito

Projeto desenvolvido para o desafio da DIO de Machine Learning aplicado à detecção de fraudes em transações reais de cartão de crédito.

## 1. O Problema e o Desbalanceamento
O dataset possui **284.807 transações**, das quais apenas **492 (0,1727%)** são fraudes (`Class = 1`) e **284.315 (99,8273%)** são transações normais (`Class = 0`).

Em cenários com desbalanceamento severo, a **acurácia engana**: um modelo que prevê "não é fraude" para todas as transações atinge **99,83% de acurácia**, mas tem **0% de Recall** na classe de fraude. Por isso, a avaliação foca na classe `1`:
- **Recall:** quantas fraudes reais o modelo conseguiu capturar (prioridade para evitar prejuízo financeiro).
- **Precisão:** quantas das transações marcadas como fraude eram de fato fraude (evita bloquear clientes legítimos).
- **F1-Score:** equilíbrio entre Precisão e Recall.
- **Curva Precisão-Recall (PR AUC):** mais informativa que a curva ROC em bases muito desbalanceadas.

## 2. Preparação dos Dados
- **Leitura direta pela URL:** o dataset é carregado via `pd.read_csv(url)` sem ser versionado no repositório (arquivo > 100 MB, listado no `.gitignore`).
- **Transformação de `Amount`:** aplicação de `np.log1p` para reduzir a assimetria de valores extremos, removendo a coluna `Amount` original.
- **Divisão estratificada:** `train_test_split` com `test_size=0.2` e `stratify=y`, preservando a proporção de ~0,17% de fraudes no treino (`227.845` linhas) e no teste (`56.962` linhas).
- **Padronização sem vazamento:** `StandardScaler` ajustado apenas nos dados de treino (`fit_transform` no treino, `transform` no teste) e encapsulado no `Pipeline` durante o `GridSearchCV`.

## 3. Comparação dos Modelos (Classe de Fraude = 1)

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | ROC AUC | PR AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (`scale_pos_weight`)** | 0,5000 | **0,8469** | 0,6288 | **0,9734** | 0,8384 |
| **Random Forest (`class_weight='balanced'`)** | **0,9059** | 0,7857 | **0,8415** | 0,9573 | **0,8630** |
| **Regressão Logística (Baseline)** | 0,8312 | 0,6531 | 0,7314 | 0,9595 | 0,7386 |

- O **XGBoost** obteve o maior **Recall** inicial (`84,69%`), capturando mais fraudes reais.
- O **Random Forest** alcançou o melhor equilíbrio (**F1-Score = 0,8415** e **PR AUC = 0,8630**) com alta precisão (`90,59%`).

## 4. Limiar de Decisão, GridSearchCV e SHAP
- **GridSearchCV (`scoring='recall'`):** com validação cruzada estratificada (`StratifiedKFold`, 3 folds) no `Pipeline` do XGBoost, os melhores hiperparâmetros foram `learning_rate=0.05`, `max_depth=3` e `n_estimators=100` (Recall médio em CV: `0,8782`).
- **Ajuste do limiar de decisão (`0.5` -> `0.3`):**
  - Com limiar `0.5`: Recall = **0,8980**, Precisão = `0,1024`.
  - Com limiar `0.3`: Recall sobe para **0,9286** (capturando ~93% das fraudes no teste), ao custo de reduzir a Precisão para `0,0443` (mais falsos positivos para revisão).
- **Explicabilidade (Importância das Variáveis e SHAP):**
  - O gráfico de importância nativa do XGBoost e os gráficos **SHAP** (`summary_plot` global e `waterfall` individual) mostram o impacto de cada componente PCA (`V1`–`V28`), `Time` e `Amount_log` na probabilidade de fraude, permitindo auditar por que uma transação específica foi sinalizada.

## 5. Diferenças em relação ao baseline da Expert
- Uso de `scale_pos_weight` no XGBoost calculado dinamicamente pela razão entre classes normais e fraudes no treino.
- Encapsulamento do `StandardScaler` + `XGBClassifier` diretamente dentro do `Pipeline` passado ao `GridSearchCV` com `StratifiedKFold`.
- Inclusão da explicação individual via `shap.plots.waterfall` além do `summary_plot` global.

## Estrutura do Repositório
- [`deteccao_fraude.ipynb`](./deteccao_fraude.ipynb): notebook completo executado com todas as tabelas, curvas e gráficos salvos.
- [`.gitignore`](./.gitignore): impede o envio de arquivos `.csv` (> 100 MB) para o GitHub.
- [`README.md`](./README.md): documentação do projeto e resultados.
