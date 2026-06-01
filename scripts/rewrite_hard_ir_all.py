"""Rewrite intermediate_representation for the remaining 42 Hard questions
(batches 28-35). Same format as the pilot: numbered decomposition plan +
SQL skeleton + filter rationale.

Templates by SQL pattern:
- TopN-por-grupo (ROW_NUMBER + PARTITION BY): top-N na partição.
- Acima-da-média (subquery + LIMIT): scalar subquery no WHERE.
- NTILE (quartil/quintil): bucketização + agregação por bucket.
- Percentual (SUM OVER () janela total): denominador via window total.
- LAG (variação temporal): agregação por mês + LAG.
- Acumulado (SUM OVER ROWS UNBOUNDED PRECEDING): soma corrente.
- RANK/DENSE_RANK: agregação numa CTE + rank externo.
- EXCEPT: diferença de conjuntos.
- PERCENTILE_CONT (mediana): WITHIN GROUP.
- COUNT(*) sobre GROUP+HAVING: subquery agrupada como contagem.
- MAX-equals-subquery / AVG-of-subagg: scalar subquery direta.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "source_questions"


NEW_IR: dict[str, str] = {
    # ---------------- B28 ----------------
    "B28-H01": """Plano de decomposição:
1. Padrão: percentual de cada grupo no total. Total por funcao = SUM em CTE;
   percentual = total / total_geral, onde total_geral vem de SUM(total) OVER ()
   (janela sem PARTITION = sobre toda a tabela).
2. CTE `t`: SELECT funcao, SUM(valor) AS total FROM fato_despesa GROUP BY funcao.
3. Query externa: SELECT funcao, total, ROUND(100.0 * total / SUM(total) OVER (), 2)
   AS pct FROM t. O 100.0 (não 100) força divisão em ponto flutuante.
4. ORDER BY total DESC, funcao ASC para listagem estável. Janela SUM OVER ()
   não é ranking — não exige tiebreaker.
5. Filtros: nenhum (sem municipio/exercicio).

Esqueleto:
  WITH t AS (SELECT funcao, SUM(valor) AS total FROM fato_despesa GROUP BY funcao)
  SELECT funcao, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, funcao ASC""",

    "B28-H02": """Plano de decomposição:
1. Padrão: top-N global filtrado por agregação. "Acima da média geral" = WHERE
   valor > (subquery scalar com AVG sobre toda a tabela), depois LIMIT 10.
2. Subquery scalar: (SELECT AVG(valor) FROM fato_despesa) — sem filtro, porque
   "média geral" significa sobre tudo.
3. Query externa: SELECT credor, valor FROM fato_despesa WHERE valor > (avg).
4. LIMIT 10 exige ORDER BY determinístico: valor DESC, id ASC (id como
   desempate na fronteira do LIMIT).
5. Filtros: nenhum de municipio/exercicio.

Esqueleto:
  SELECT credor, valor FROM fato_despesa
  WHERE valor > (SELECT AVG(valor) FROM fato_despesa)
  ORDER BY valor DESC, id ASC LIMIT 10""",

    # ---------------- B29 ----------------
    "B29-H01": """Plano de decomposição:
1. Padrão: rank sobre métrica agregada + top-N. Total por credor = SUM em CTE;
   ranking = DENSE_RANK() (escolho DENSE_RANK porque a pergunta pede "posição"
   compacta, sem pular números em empates).
2. CTE `t`: SELECT credor, SUM(valor) AS total FROM fato_despesa GROUP BY credor.
3. Query externa: SELECT credor, total, DENSE_RANK() OVER (ORDER BY total DESC)
   AS posicao FROM t.
4. ORDER BY total DESC, credor ASC + LIMIT 10. O credor ASC estabiliza a
   fronteira do LIMIT em caso de empate de total.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT credor, SUM(valor) AS total FROM fato_despesa GROUP BY credor)
  SELECT credor, total, DENSE_RANK() OVER (ORDER BY total DESC) AS posicao
  FROM t ORDER BY total DESC, credor ASC LIMIT 10""",

    "B29-H02": """Plano de decomposição:
1. Padrão: linha(s) com o máximo de uma coluna. "De maior valor de todas" =
   WHERE valor = (SELECT MAX(valor) FROM ...). Pode retornar mais de uma linha
   se houver empate, mas a pergunta não pede top-1 estrito.
2. Subquery scalar: (SELECT MAX(valor) FROM fato_despesa) — sem filtro, porque
   "de todas" significa sobre tudo.
3. Query externa: SELECT funcao, valor, credor FROM fato_despesa WHERE valor =
   (max).
4. Sem ORDER BY / LIMIT — sem necessidade de tiebreaker para uma única linha
   esperada, e o conjunto de empates (se houver) é determinístico por valor.
5. Filtros: nenhum.

Esqueleto:
  SELECT funcao, valor, credor FROM fato_despesa
  WHERE valor = (SELECT MAX(valor) FROM fato_despesa)""",

    "B29-H03": """Plano de decomposição:
1. Padrão: percentual de cada grupo no total (mesmo padrão de B28-H01, em
   licitacoes). Total por modalidade = SUM em CTE; denominador via SUM(total)
   OVER ().
2. CTE `t`: SELECT modalidade, SUM(valor) AS total FROM fato_licitacao GROUP
   BY modalidade.
3. Query externa: ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct.
4. ORDER BY total DESC, modalidade ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT modalidade, SUM(valor) AS total FROM fato_licitacao GROUP BY modalidade)
  SELECT modalidade, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, modalidade ASC""",

    # ---------------- B31 ----------------
    "B31-H01": """Plano de decomposição:
1. Padrão: percentual por grupo + top-N. Total por subfuncao = SUM em CTE;
   percentual via SUM(total) OVER (); LIMIT 10.
2. CTE `t`: SELECT subfuncao, SUM(valor) AS total FROM fato_despesa GROUP BY
   subfuncao.
3. Query externa: ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct.
4. ORDER BY total DESC, subfuncao ASC + LIMIT 10 (subfuncao ASC estabiliza a
   fronteira do LIMIT).
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT subfuncao, SUM(valor) AS total FROM fato_despesa GROUP BY subfuncao)
  SELECT subfuncao, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, subfuncao ASC LIMIT 10""",

    # ---------------- B32 ----------------
    "B32-H01": """Plano de decomposição:
1. Padrão: top-1 por grupo via ROW_NUMBER, sobre tabelas em join. Para cada
   funcao quero o item de maior total; isso vive na dim_item_despesa, mas a
   funcao está em fato_despesa → preciso de JOIN.
2. CTE `r`: JOIN dim_item_despesa it INNER JOIN fato_despesa d ON it.fato_despesa_id
   = d.id. Projeto d.funcao, it.item, it.total, e calculo rn = ROW_NUMBER()
   OVER (PARTITION BY d.funcao ORDER BY it.total DESC, it.fato_despesa_id ASC,
   it.seq ASC). Os desempates (fato_despesa_id, seq) refletem a chave composta
   real da dim_item_despesa.
3. Query externa: WHERE rn = 1 (top-1 por funcao); LIMIT 10 sobre as funcoes
   restantes.
4. ORDER BY total DESC, funcao ASC para a fronteira do LIMIT 10 ser
   determinística.
5. Filtros: nenhum de municipio/exercicio.

Esqueleto:
  WITH r AS (
    SELECT d.funcao, it.item, it.total,
           ROW_NUMBER() OVER (PARTITION BY d.funcao
                              ORDER BY it.total DESC,
                                       it.fato_despesa_id ASC, it.seq ASC) AS rn
    FROM dim_item_despesa it INNER JOIN fato_despesa d ON it.fato_despesa_id = d.id
  )
  SELECT funcao, item, total FROM r WHERE rn = 1
  ORDER BY total DESC, funcao ASC LIMIT 10""",

    "B32-H02": """Plano de decomposição:
1. Padrão: rank sobre contagem por grupo. Quantidade por modalidade =
   COUNT(*) em CTE; ranking = RANK() (a pergunta pede "posição", e RANK trata
   empates dando o mesmo número).
2. CTE `t`: SELECT modalidade, COUNT(*) AS qtd FROM fato_licitacao GROUP BY
   modalidade.
3. Query externa: SELECT modalidade, qtd, RANK() OVER (ORDER BY qtd DESC) AS
   posicao FROM t.
4. ORDER BY qtd DESC, modalidade ASC (modalidade ASC desempata na listagem).
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT modalidade, COUNT(*) AS qtd FROM fato_licitacao GROUP BY modalidade)
  SELECT modalidade, qtd, RANK() OVER (ORDER BY qtd DESC) AS posicao
  FROM t ORDER BY qtd DESC, modalidade ASC""",

    "B32-H03": """Plano de decomposição:
1. Padrão: top-N global filtrado por média (mesmo de B28-H02, em licitacoes).
   WHERE valor > (SELECT AVG(valor) FROM fato_licitacao), LIMIT 10.
2. Subquery scalar sem filtro = "média geral".
3. Query externa: SELECT objeto, valor FROM fato_licitacao WHERE valor > (avg).
4. ORDER BY valor DESC, id ASC + LIMIT 10 (id ASC = desempate na fronteira).
5. Filtros: nenhum.

Esqueleto:
  SELECT objeto, valor FROM fato_licitacao
  WHERE valor > (SELECT AVG(valor) FROM fato_licitacao)
  ORDER BY valor DESC, id ASC LIMIT 10""",

    "B32-H04": """Plano de decomposição:
1. Padrão: bucketização por quartil + agregação por bucket. Quartis = NTILE(4)
   ordenado por valor.
2. CTE `q`: SELECT valor, NTILE(4) OVER (ORDER BY valor ASC, id ASC) AS quartil
   FROM fato_receita. O id ASC desempata receitas com mesmo valor — sem ele,
   empates podem cair em quartis diferentes entre execuções, mudando o COUNT
   e o SUM por bucket.
3. Query externa: GROUP BY quartil, COUNT(*) AS qtd, SUM(valor) AS total.
4. ORDER BY quartil ASC (1º ao 4º).
5. Filtros: nenhum.

Esqueleto:
  WITH q AS (SELECT valor, NTILE(4) OVER (ORDER BY valor ASC, id ASC) AS quartil
             FROM fato_receita)
  SELECT quartil, COUNT(*) AS qtd, SUM(valor) AS total
  FROM q GROUP BY quartil ORDER BY quartil ASC""",

    "B32-H05": """Plano de decomposição:
1. Padrão: agregação mensal + total acumulado. Total por mês = SUM em CTE;
   acumulado = SUM() OVER (ORDER BY mes ROWS UNBOUNDED PRECEDING ... CURRENT ROW).
2. CTE `m`: SELECT EXTRACT(MONTH FROM data) AS mes, SUM(valor) AS total FROM
   fato_receita WHERE data IS NOT NULL GROUP BY EXTRACT(MONTH FROM data). O
   filtro IS NOT NULL evita um grupo com mes=NULL que distorce a série.
3. Query externa: SELECT mes, total, SUM(total) OVER (ORDER BY mes ROWS
   BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS acumulado FROM m.
4. ORDER BY mes ASC. Após o GROUP BY, 'mes' é único — janela e saída
   determinísticas.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data) AS mes, SUM(valor) AS total
             FROM fato_receita WHERE data IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data))
  SELECT mes, total,
         SUM(total) OVER (ORDER BY mes ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS acumulado
  FROM m ORDER BY mes ASC""",

    "B32-H06": """Plano de decomposição:
1. Padrão: diferença de conjuntos. "Funcoes nas despesas mas não no orcamento"
   = EXCEPT entre duas projeções de uma única coluna.
2. Primeira projeção: SELECT funcao FROM fato_despesa.
3. EXCEPT.
4. Segunda projeção: SELECT funcao FROM fato_orcamento_despesa.
5. EXCEPT já elimina duplicatas; ORDER BY funcao ASC dá saída determinística
   (coluna única, sem LIMIT).
6. Filtros: nenhum.

Esqueleto:
  SELECT funcao FROM fato_despesa
  EXCEPT
  SELECT funcao FROM fato_orcamento_despesa
  ORDER BY funcao ASC""",

    "B32-H07": """Plano de decomposição:
1. Padrão: mediana. NÃO é AVG. Em Postgres uso PERCENTILE_CONT(0.5) WITHIN
   GROUP (ORDER BY <coluna>), que faz interpolação linear entre os dois
   valores centrais.
2. Query direta, sem CTE: SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY
   valor) AS mediana FROM fato_despesa.
3. Sem GROUP BY (mediana global), sem ORDER BY/LIMIT (uma única linha).
4. Filtros: nenhum.

Esqueleto:
  SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY valor) AS mediana
  FROM fato_despesa""",

    "B32-H08": """Plano de decomposição:
1. Padrão: contar grupos que passam de um limiar de agregação. Não dá pra
   filtrar com WHERE — preciso de HAVING. E para contar grupos eu agrupo
   numa subquery e conto as linhas dela.
2. Subquery `sub`: SELECT credor, SUM(valor) AS total FROM fato_despesa GROUP
   BY credor HAVING SUM(valor) > 1000000. Cada linha = um credor que passou
   do limiar.
3. Query externa: SELECT COUNT(*) AS qtd FROM (sub) — conto quantos credores
   sobraram.
4. Sem ORDER BY/LIMIT (resultado escalar).
5. Filtros: nenhum (só o HAVING dentro da subquery).

Esqueleto:
  SELECT COUNT(*) AS qtd FROM (
    SELECT credor, SUM(valor) AS total
    FROM fato_despesa GROUP BY credor
    HAVING SUM(valor) > 1000000
  ) sub""",

    "B32-H09": """Plano de decomposição:
1. Padrão: agregação mensal + variação vs mês anterior (LAG). Total por mês
   em CTE; variação = total - LAG(total) na query externa.
2. CTE `m`: SELECT EXTRACT(MONTH FROM data_de_pagamento) AS mes, SUM(valor)
   AS total FROM fato_despesa WHERE data_de_pagamento IS NOT NULL GROUP BY
   EXTRACT(MONTH FROM data_de_pagamento).
3. Query externa: SELECT mes, total, total - LAG(total) OVER (ORDER BY mes)
   AS variacao FROM m. O LAG opera sobre o mês já agregado (chave única).
4. ORDER BY mes ASC. Pós-GROUP BY, 'mes' é único — janela e saída
   determinísticas.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data_de_pagamento) AS mes,
                    SUM(valor) AS total
             FROM fato_despesa WHERE data_de_pagamento IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data_de_pagamento))
  SELECT mes, total, total - LAG(total) OVER (ORDER BY mes) AS variacao
  FROM m ORDER BY mes ASC""",

    # ---------------- B33 ----------------
    "B33-H01": """Plano de decomposição:
1. Padrão: top-1 por grupo via ROW_NUMBER + JOIN. Para cada modalidade quero
   o contrato de maior valor_global. modalidade está em fato_licitacao,
   valor_global em dim_contrato → preciso de INNER JOIN.
2. CTE `r`: JOIN dim_contrato ct INNER JOIN fato_licitacao l ON ct.fato_licitacao_id
   = l.id. Projeto l.modalidade, ct.contratado, ct.valor_global, e rn =
   ROW_NUMBER() OVER (PARTITION BY l.modalidade ORDER BY ct.valor_global DESC,
   ct.fato_licitacao_id ASC, ct.seq ASC). Os desempates (fato_licitacao_id,
   seq) refletem a chave composta real do dim_contrato.
3. Query externa: WHERE rn = 1.
4. ORDER BY valor_global DESC, modalidade ASC para apresentação determinística.
5. Filtros: nenhum.

Esqueleto:
  WITH r AS (
    SELECT l.modalidade, ct.contratado, ct.valor_global,
           ROW_NUMBER() OVER (PARTITION BY l.modalidade
                              ORDER BY ct.valor_global DESC,
                                       ct.fato_licitacao_id ASC, ct.seq ASC) AS rn
    FROM dim_contrato ct INNER JOIN fato_licitacao l ON ct.fato_licitacao_id = l.id
  )
  SELECT modalidade, contratado, valor_global FROM r WHERE rn = 1
  ORDER BY valor_global DESC, modalidade ASC""",

    "B33-H02": """Plano de decomposição:
1. Padrão: contagem mensal + variação vs mês anterior (LAG). Igual ao padrão
   de B32-H09, mas com COUNT em vez de SUM.
2. CTE `m`: SELECT EXTRACT(MONTH FROM data_abertura) AS mes, COUNT(*) AS qtd
   FROM fato_licitacao WHERE data_abertura IS NOT NULL GROUP BY
   EXTRACT(MONTH FROM data_abertura).
3. Query externa: SELECT mes, qtd, qtd - LAG(qtd) OVER (ORDER BY mes) AS
   variacao FROM m.
4. ORDER BY mes ASC. Pós-GROUP BY, 'mes' é único — determinístico.
5. Filtros: só IS NOT NULL na data_abertura.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data_abertura) AS mes, COUNT(*) AS qtd
             FROM fato_licitacao WHERE data_abertura IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data_abertura))
  SELECT mes, qtd, qtd - LAG(qtd) OVER (ORDER BY mes) AS variacao
  FROM m ORDER BY mes ASC""",

    "B33-H03": """Plano de decomposição:
1. Padrão: rank sobre métrica agregada + top-N. Total por fonte_de_recurso
   (singular, em fato_despesa) = SUM em CTE; RANK externo.
2. CTE `t`: SELECT fonte_de_recurso, SUM(valor) AS total FROM fato_despesa
   GROUP BY fonte_de_recurso.
3. Query externa: SELECT fonte_de_recurso, total, RANK() OVER (ORDER BY total
   DESC) AS posicao FROM t.
4. ORDER BY total DESC, fonte_de_recurso ASC + LIMIT 10 (desempate na
   fronteira).
5. Filtros: nenhum. Atenção ao nome da coluna: em fato_despesa é singular
   ('fonte_de_recurso'), não plural.

Esqueleto:
  WITH t AS (SELECT fonte_de_recurso, SUM(valor) AS total
             FROM fato_despesa GROUP BY fonte_de_recurso)
  SELECT fonte_de_recurso, total,
         RANK() OVER (ORDER BY total DESC) AS posicao
  FROM t ORDER BY total DESC, fonte_de_recurso ASC LIMIT 10""",

    "B33-H04": """Plano de decomposição:
1. Padrão: bucketização por quintil + agregação por bucket. Quintis = NTILE(5).
2. CTE `q`: SELECT valor, NTILE(5) OVER (ORDER BY valor ASC, id ASC) AS quintil
   FROM fato_licitacao. id ASC garante atribuição determinística em empates.
3. Query externa: GROUP BY quintil, COUNT(*) AS qtd, SUM(valor) AS total.
4. ORDER BY quintil ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH q AS (SELECT valor, NTILE(5) OVER (ORDER BY valor ASC, id ASC) AS quintil
             FROM fato_licitacao)
  SELECT quintil, COUNT(*) AS qtd, SUM(valor) AS total
  FROM q GROUP BY quintil ORDER BY quintil ASC""",

    "B33-H05": """Plano de decomposição:
1. Padrão: agregação mensal + total acumulado (SUM ROWS UNBOUNDED PRECEDING).
   Mesma estrutura de B32-H05, em fato_despesa com data_de_pagamento.
2. CTE `m`: SELECT EXTRACT(MONTH FROM data_de_pagamento) AS mes, SUM(valor)
   AS total FROM fato_despesa WHERE data_de_pagamento IS NOT NULL GROUP BY
   EXTRACT(MONTH FROM data_de_pagamento).
3. Query externa: SUM(total) OVER (ORDER BY mes ROWS BETWEEN UNBOUNDED
   PRECEDING AND CURRENT ROW) AS acumulado.
4. ORDER BY mes ASC. Pós-GROUP BY, 'mes' é único.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data_de_pagamento) AS mes,
                    SUM(valor) AS total
             FROM fato_despesa WHERE data_de_pagamento IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data_de_pagamento))
  SELECT mes, total,
         SUM(total) OVER (ORDER BY mes ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS acumulado
  FROM m ORDER BY mes ASC""",

    "B33-H06": """Plano de decomposição:
1. Padrão: mediana (mesmo de B32-H07, em receitas). PERCENTILE_CONT(0.5)
   WITHIN GROUP — não usar AVG.
2. Query direta: SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY valor) AS
   mediana FROM fato_receita.
3. Sem GROUP BY (mediana global), sem ORDER BY/LIMIT.
4. Filtros: nenhum.

Esqueleto:
  SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY valor) AS mediana
  FROM fato_receita""",

    "B33-H07": """Plano de decomposição:
1. Padrão: média de agregação por grupo. "Média das somas por credor" exige
   primeiro agregar (SUM por credor), depois tirar a média desses totais.
   AVG(valor) direto daria um número diferente (média ponderada por linha).
2. Subquery `sub`: SELECT credor, SUM(valor) AS total FROM fato_despesa GROUP
   BY credor. Cada linha = um credor com seu total.
3. Query externa: SELECT AVG(total) AS media_por_credor FROM (sub).
4. Sem ORDER BY/LIMIT (resultado escalar).
5. Filtros: nenhum.

Esqueleto:
  SELECT AVG(total) AS media_por_credor FROM (
    SELECT credor, SUM(valor) AS total
    FROM fato_despesa GROUP BY credor
  ) sub""",

    "B33-H08": """Plano de decomposição:
1. Padrão: percentual por grupo (mesmo de B28-H01, em licitacoes). Total por
   tipo = SUM em CTE; denominador via SUM(total) OVER ().
2. CTE `t`: SELECT tipo, SUM(valor) AS total FROM fato_licitacao GROUP BY tipo.
3. Query externa: ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct.
4. ORDER BY total DESC, tipo ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT tipo, SUM(valor) AS total FROM fato_licitacao GROUP BY tipo)
  SELECT tipo, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, tipo ASC""",

    "B33-H09": """Plano de decomposição:
1. Padrão: diferença de conjuntos entre duas tabelas. "Credores que nunca são
   contratados" = EXCEPT entre credores de fato_despesa e contratados de
   dim_contrato.
2. Primeira projeção: SELECT credor FROM fato_despesa.
3. EXCEPT.
4. Segunda projeção: SELECT contratado FROM dim_contrato.
5. EXCEPT remove duplicatas. Resultado é coluna única — ORDER BY credor ASC
   é determinístico sem LIMIT.
6. Filtros: nenhum.

Esqueleto:
  SELECT credor FROM fato_despesa
  EXCEPT
  SELECT contratado FROM dim_contrato
  ORDER BY credor ASC""",

    "B33-H10": """Plano de decomposição:
1. Padrão: top-1 por grupo via ROW_NUMBER. Para cada fonte_de_recursos
   (plural, em fato_receita), quero a receita de maior valor.
2. CTE `r`: SELECT fonte_de_recursos, nome, valor, ROW_NUMBER() OVER
   (PARTITION BY fonte_de_recursos ORDER BY valor DESC, id ASC) AS rn FROM
   fato_receita. id ASC desempata receitas de mesmo valor na partição.
3. Query externa: WHERE rn = 1.
4. ORDER BY valor DESC, fonte_de_recursos ASC + LIMIT 10 (fonte_de_recursos
   ASC estabiliza a fronteira do LIMIT).
5. Filtros: nenhum. Atenção: em fato_receita a coluna é 'fonte_de_recursos'
   (plural).

Esqueleto:
  WITH r AS (
    SELECT fonte_de_recursos, nome, valor,
           ROW_NUMBER() OVER (PARTITION BY fonte_de_recursos
                              ORDER BY valor DESC, id ASC) AS rn
    FROM fato_receita
  )
  SELECT fonte_de_recursos, nome, valor FROM r WHERE rn = 1
  ORDER BY valor DESC, fonte_de_recursos ASC LIMIT 10""",

    "B33-H11": """Plano de decomposição:
1. Padrão: top-N global filtrado por média (mesmo de B28-H02/B32-H03). WHERE
   valor > (subquery scalar AVG sobre toda a tabela), LIMIT 10.
2. Subquery scalar: (SELECT AVG(valor) FROM fato_licitacao) — sem filtro.
3. Query externa: SELECT l.modalidade, l.objeto, l.valor FROM fato_licitacao l
   WHERE l.valor > (avg).
4. ORDER BY l.valor DESC, l.id ASC + LIMIT 10.
5. Filtros: nenhum.

Esqueleto:
  SELECT l.modalidade, l.objeto, l.valor FROM fato_licitacao l
  WHERE l.valor > (SELECT AVG(valor) FROM fato_licitacao)
  ORDER BY l.valor DESC, l.id ASC LIMIT 10""",

    # ---------------- B34 ----------------
    "B34-H01": """Plano de decomposição:
1. Padrão: top-1 por grupo via ROW_NUMBER + JOIN com chave composta. Quero a
   maior despesa por unidade gestora; nome está em dim_unidade_gestora, valor
   em fato_despesa. O JOIN precisa de (municipio, exercicio,
   unidade_gestora_id = id) — chave composta padrão deste schema.
2. CTE `r`: INNER JOIN nessa chave composta; projeto ug.nome, d.credor, d.valor,
   rn = ROW_NUMBER() OVER (PARTITION BY ug.nome ORDER BY d.valor DESC,
   d.id ASC). id ASC desempata.
3. Query externa: WHERE rn = 1; LIMIT 10.
4. ORDER BY valor DESC, nome ASC para a fronteira do LIMIT 10.
5. Filtros: nenhum de municipio/exercicio (eles aparecem no JOIN, não no WHERE).

Esqueleto:
  WITH r AS (
    SELECT ug.nome, d.credor, d.valor,
           ROW_NUMBER() OVER (PARTITION BY ug.nome
                              ORDER BY d.valor DESC, d.id ASC) AS rn
    FROM fato_despesa d
    INNER JOIN dim_unidade_gestora ug
      ON d.municipio = ug.municipio
     AND d.exercicio = ug.exercicio
     AND d.unidade_gestora_id = ug.id
  )
  SELECT nome, credor, valor FROM r WHERE rn = 1
  ORDER BY valor DESC, nome ASC LIMIT 10""",

    "B34-H02": """Plano de decomposição:
1. Padrão: contagem mensal + variação (LAG). Mesma estrutura de B33-H02, em
   fato_receita.
2. CTE `m`: SELECT EXTRACT(MONTH FROM data) AS mes, COUNT(*) AS qtd FROM
   fato_receita WHERE data IS NOT NULL GROUP BY EXTRACT(MONTH FROM data).
3. Query externa: SELECT mes, qtd, qtd - LAG(qtd) OVER (ORDER BY mes) AS
   variacao FROM m.
4. ORDER BY mes ASC. Pós-GROUP BY 'mes' é único — determinístico.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data) AS mes, COUNT(*) AS qtd
             FROM fato_receita WHERE data IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data))
  SELECT mes, qtd, qtd - LAG(qtd) OVER (ORDER BY mes) AS variacao
  FROM m ORDER BY mes ASC""",

    "B34-H03": """Plano de decomposição:
1. Padrão: top-N filtrado por média global, com JOIN. WHERE total > (média
   geral dos itens), LIMIT 10. Preciso de JOIN com fato_despesa para
   referenciar item junto (estrutura típica do schema), mas o filtro de
   média vem só de dim_item_despesa.
2. Subquery scalar: (SELECT AVG(total) FROM dim_item_despesa) — sem filtro.
3. Query externa: SELECT it.item, it.total FROM dim_item_despesa it INNER
   JOIN fato_despesa d ON it.fato_despesa_id = d.id WHERE it.total > (avg).
4. ORDER BY it.total DESC, it.fato_despesa_id ASC, it.seq ASC + LIMIT 10
   (chave composta desempata na fronteira).
5. Filtros: nenhum.

Esqueleto:
  SELECT it.item, it.total
  FROM dim_item_despesa it
  INNER JOIN fato_despesa d ON it.fato_despesa_id = d.id
  WHERE it.total > (SELECT AVG(total) FROM dim_item_despesa)
  ORDER BY it.total DESC, it.fato_despesa_id ASC, it.seq ASC LIMIT 10""",

    "B34-H04": """Plano de decomposição:
1. Padrão: rank sobre média por grupo. AVG(valor) por tipo em CTE; RANK()
   sobre a média.
2. CTE `t`: SELECT tipo, AVG(valor) AS media FROM fato_licitacao GROUP BY tipo.
3. Query externa: SELECT tipo, media, RANK() OVER (ORDER BY media DESC) AS
   posicao FROM t.
4. ORDER BY media DESC, tipo ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT tipo, AVG(valor) AS media FROM fato_licitacao GROUP BY tipo)
  SELECT tipo, media, RANK() OVER (ORDER BY media DESC) AS posicao
  FROM t ORDER BY media DESC, tipo ASC""",

    "B34-H05": """Plano de decomposição:
1. Padrão: percentual por grupo + top-N. Total por categoria_economica =
   SUM em CTE; denominador via SUM(total) OVER (); LIMIT 10.
2. CTE `t`: SELECT categoria_economica, SUM(valor) AS total FROM fato_despesa
   GROUP BY categoria_economica.
3. Query externa: ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct.
4. ORDER BY total DESC, categoria_economica ASC + LIMIT 10.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT categoria_economica, SUM(valor) AS total
             FROM fato_despesa GROUP BY categoria_economica)
  SELECT categoria_economica, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, categoria_economica ASC LIMIT 10""",

    "B34-H06": """Plano de decomposição:
1. Padrão: bucketização por quartil + agregação por bucket. NTILE(4) por
   valor_orcado em fato_orcamento_despesa.
2. CTE `q`: SELECT valor_orcado, NTILE(4) OVER (ORDER BY valor_orcado ASC,
   id ASC) AS quartil FROM fato_orcamento_despesa. id ASC desempata.
3. Query externa: GROUP BY quartil, COUNT(*) AS qtd, SUM(valor_orcado) AS total.
4. ORDER BY quartil ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH q AS (SELECT valor_orcado, NTILE(4) OVER (ORDER BY valor_orcado ASC, id ASC) AS quartil
             FROM fato_orcamento_despesa)
  SELECT quartil, COUNT(*) AS qtd, SUM(valor_orcado) AS total
  FROM q GROUP BY quartil ORDER BY quartil ASC""",

    "B34-H07": """Plano de decomposição:
1. Padrão: mediana (mesmo de B32-H07/B33-H06, em licitacoes). PERCENTILE_CONT(0.5)
   WITHIN GROUP — não usar AVG.
2. Query direta: SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY valor) AS
   mediana FROM fato_licitacao.
3. Sem GROUP BY / ORDER BY / LIMIT.
4. Filtros: nenhum.

Esqueleto:
  SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY valor) AS mediana
  FROM fato_licitacao""",

    "B34-H08": """Plano de decomposição:
1. Padrão: contar grupos que passam de um limiar de agregação (mesmo de
   B32-H08, com funcao em vez de credor). HAVING SUM(valor) > 50000000 na
   subquery, COUNT(*) externo.
2. Subquery `sub`: SELECT funcao, SUM(valor) AS total FROM fato_despesa GROUP
   BY funcao HAVING SUM(valor) > 50000000.
3. Query externa: SELECT COUNT(*) AS qtd FROM (sub).
4. Sem ORDER BY/LIMIT (escalar).
5. Filtros: nenhum (HAVING dentro da subquery).

Esqueleto:
  SELECT COUNT(*) AS qtd FROM (
    SELECT funcao, SUM(valor) AS total
    FROM fato_despesa GROUP BY funcao
    HAVING SUM(valor) > 50000000
  ) sub""",

    # ---------------- B35 ----------------
    "B35-H01": """Plano de decomposição:
1. Padrão: agregação mensal + variação (LAG). Igual ao padrão de B32-H09, em
   fato_lancamento com SUM(deposito).
2. CTE `m`: SELECT EXTRACT(MONTH FROM data) AS mes, SUM(deposito) AS total
   FROM fato_lancamento WHERE data IS NOT NULL GROUP BY EXTRACT(MONTH FROM data).
3. Query externa: SELECT mes, total, total - LAG(total) OVER (ORDER BY mes)
   AS variacao FROM m.
4. ORDER BY mes ASC.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data) AS mes, SUM(deposito) AS total
             FROM fato_lancamento WHERE data IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data))
  SELECT mes, total, total - LAG(total) OVER (ORDER BY mes) AS variacao
  FROM m ORDER BY mes ASC""",

    "B35-H02": """Plano de decomposição:
1. Padrão: rank sobre contagem por grupo + top-N. COUNT(*) por credor em CTE;
   RANK() externo.
2. CTE `t`: SELECT credor, COUNT(*) AS qtd FROM fato_despesa GROUP BY credor.
3. Query externa: SELECT credor, qtd, RANK() OVER (ORDER BY qtd DESC) AS
   posicao FROM t.
4. ORDER BY qtd DESC, credor ASC + LIMIT 10.
5. Filtros: nenhum.

Esqueleto:
  WITH t AS (SELECT credor, COUNT(*) AS qtd FROM fato_despesa GROUP BY credor)
  SELECT credor, qtd, RANK() OVER (ORDER BY qtd DESC) AS posicao
  FROM t ORDER BY qtd DESC, credor ASC LIMIT 10""",

    "B35-H03": """Plano de decomposição:
1. Padrão: quartis (NTILE 4) + agregação por bucket, em fato_orcamento_receita.
2. CTE `q`: SELECT valor, NTILE(4) OVER (ORDER BY valor ASC, id ASC) AS
   quartil FROM fato_orcamento_receita. id ASC desempata.
3. Query externa: GROUP BY quartil, COUNT(*) AS qtd, SUM(valor) AS total.
4. ORDER BY quartil ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH q AS (SELECT valor, NTILE(4) OVER (ORDER BY valor ASC, id ASC) AS quartil
             FROM fato_orcamento_receita)
  SELECT quartil, COUNT(*) AS qtd, SUM(valor) AS total
  FROM q GROUP BY quartil ORDER BY quartil ASC""",

    "B35-H04": """Plano de decomposição:
1. Padrão: agregação mensal + acumulado (SUM ROWS UNBOUNDED PRECEDING). Mesma
   estrutura de B32-H05/B33-H05, em fato_licitacao com data_abertura.
2. CTE `m`: SELECT EXTRACT(MONTH FROM data_abertura) AS mes, SUM(valor) AS
   total FROM fato_licitacao WHERE data_abertura IS NOT NULL GROUP BY
   EXTRACT(MONTH FROM data_abertura).
3. Query externa: SUM(total) OVER (ORDER BY mes ROWS BETWEEN UNBOUNDED
   PRECEDING AND CURRENT ROW) AS acumulado.
4. ORDER BY mes ASC. Pós-GROUP BY 'mes' é único.
5. Filtros: só IS NOT NULL na data.

Esqueleto:
  WITH m AS (SELECT EXTRACT(MONTH FROM data_abertura) AS mes, SUM(valor) AS total
             FROM fato_licitacao WHERE data_abertura IS NOT NULL
             GROUP BY EXTRACT(MONTH FROM data_abertura))
  SELECT mes, total,
         SUM(total) OVER (ORDER BY mes ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS acumulado
  FROM m ORDER BY mes ASC""",

    "B35-H05": """Plano de decomposição:
1. Padrão: percentual por grupo + top-N. SUM(valor) por fonte_de_recursos
   (plural, em fato_receita) em CTE; denominador via SUM(total) OVER ().
2. CTE `t`: SELECT fonte_de_recursos, SUM(valor) AS total FROM fato_receita
   GROUP BY fonte_de_recursos.
3. Query externa: ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct.
4. ORDER BY total DESC, fonte_de_recursos ASC + LIMIT 10.
5. Filtros: nenhum. Atenção: em fato_receita a coluna é plural ('fonte_de_recursos').

Esqueleto:
  WITH t AS (SELECT fonte_de_recursos, SUM(valor) AS total
             FROM fato_receita GROUP BY fonte_de_recursos)
  SELECT fonte_de_recursos, total, ROUND(100.0 * total / SUM(total) OVER (), 2) AS pct
  FROM t ORDER BY total DESC, fonte_de_recursos ASC LIMIT 10""",

    "B35-H06": """Plano de decomposição:
1. Padrão: top-1 por grupo via ROW_NUMBER, sem JOIN. modalidade, objeto e
   valor estão todos em fato_licitacao.
2. CTE `r`: SELECT modalidade, objeto, valor, ROW_NUMBER() OVER (PARTITION BY
   modalidade ORDER BY valor DESC, id ASC) AS rn FROM fato_licitacao. id ASC
   desempata.
3. Query externa: WHERE rn = 1.
4. ORDER BY valor DESC, modalidade ASC.
5. Filtros: nenhum.

Esqueleto:
  WITH r AS (
    SELECT modalidade, objeto, valor,
           ROW_NUMBER() OVER (PARTITION BY modalidade
                              ORDER BY valor DESC, id ASC) AS rn
    FROM fato_licitacao
  )
  SELECT modalidade, objeto, valor FROM r WHERE rn = 1
  ORDER BY valor DESC, modalidade ASC""",

    "B35-H07": """Plano de decomposição:
1. Padrão: top-N global filtrado por média (mesmo de B28-H02/B32-H03/B33-H11,
   em fato_receita).
2. Subquery scalar: (SELECT AVG(valor) FROM fato_receita) — sem filtro.
3. Query externa: SELECT nome, valor FROM fato_receita WHERE valor > (avg).
4. ORDER BY valor DESC, id ASC + LIMIT 10.
5. Filtros: nenhum.

Esqueleto:
  SELECT nome, valor FROM fato_receita
  WHERE valor > (SELECT AVG(valor) FROM fato_receita)
  ORDER BY valor DESC, id ASC LIMIT 10""",

    "B35-H08": """Plano de decomposição:
1. Padrão: contar grupos que passam de um limiar de agregação, com AVG no
   HAVING (variante de B32-H08/B34-H08).
2. Subquery `sub`: SELECT modalidade, AVG(valor) AS media FROM fato_licitacao
   GROUP BY modalidade HAVING AVG(valor) > 100000.
3. Query externa: SELECT COUNT(*) AS qtd FROM (sub).
4. Sem ORDER BY/LIMIT (escalar).
5. Filtros: nenhum (HAVING dentro da subquery).

Esqueleto:
  SELECT COUNT(*) AS qtd FROM (
    SELECT modalidade, AVG(valor) AS media
    FROM fato_licitacao GROUP BY modalidade
    HAVING AVG(valor) > 100000
  ) sub""",
}


def rewrite_file(file_name: str) -> int:
    fp = ROOT / file_name
    data = json.loads(fp.read_text())
    n = 0
    for q in data:
        qid = q["id"]
        if qid in NEW_IR:
            q["reasoning"]["intermediate_representation"] = NEW_IR[qid]
            n += 1
    fp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return n


if __name__ == "__main__":
    files = [
        "batch_28.json", "batch_29.json", "batch_31.json",
        "batch_32.json", "batch_33.json", "batch_34.json",
        "batch_35.json",
    ]
    total = 0
    for f in files:
        n = rewrite_file(f)
        print(f"{f}: {n}")
        total += n
    print(f"total rewritten: {total}")
    assert total == 42, f"esperava 42, obtive {total}"
    # sanity: no NEW_IR key was orphaned
    seen = set()
    for f in files:
        data = json.loads((ROOT / f).read_text())
        for q in data:
            if q["id"] in NEW_IR:
                seen.add(q["id"])
    missing = set(NEW_IR) - seen
    assert not missing, f"chaves orfãs: {missing}"
    print("ok")
