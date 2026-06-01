"""Pilot rewrite of intermediate_representation for the 4 Hard questions in
batch_26 and batch_27. New IR format = decomposition plan in prose
(diagnostic + step-by-step CTEs + determinism rationale + skeleton).

Only touches reasoning.intermediate_representation; everything else
(gold_sql, flawed_sql, broken_sql, schema_links, etc.) stays as-is.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "source_questions"

NEW_IR = {
    "B26-H01": """Plano de decomposição:
1. Padrão: top-1 por grupo. Para cada funcao, quero a linha com maior
   valor. Isso é window function ROW_NUMBER particionada por funcao.
2. CTE `ranked`: leio fato_despesa projetando funcao, credor, valor, e
   calculo rn = ROW_NUMBER() OVER (PARTITION BY funcao ORDER BY valor DESC,
   id ASC). O id ASC é tiebreaker — sem ele, despesas de mesmo valor numa
   mesma funcao trocam de posição entre execuções.
3. Query externa: WHERE rn = 1 pega só a top-1 de cada partição;
   SELECT funcao, credor, valor; ORDER BY valor DESC, funcao ASC para
   apresentação determinística.
4. Filtros: nenhum. A pergunta diz "para cada função" — agrego sobre toda a
   tabela, sem municipio nem exercicio.

Esqueleto:
  WITH ranked AS (
    SELECT funcao, credor, valor,
           ROW_NUMBER() OVER (PARTITION BY funcao
                              ORDER BY valor DESC, id ASC) AS rn
    FROM fato_despesa
  )
  SELECT funcao, credor, valor FROM ranked WHERE rn = 1
  ORDER BY valor DESC, funcao ASC""",

    "B26-H02": """Plano de decomposição:
1. Padrão: agregação temporal + diferença com a janela anterior. Total por
   mês + variação vs mês anterior = SUM em CTE mensal, depois LAG na CTE.
2. CTE `mensal`: agrego SUM(valor_pago) por EXTRACT(MONTH FROM
   data_pagamento) sobre dim_empenho_subempenho. WHERE data_pagamento IS
   NOT NULL é obrigatório — sem ele, linhas sem data viram grupo com
   mes=NULL e distorcem a série mensal.
3. Query externa: SELECT mes, total, total - LAG(total) OVER (ORDER BY mes)
   AS variacao FROM mensal. O LAG sobre os totais já agregados dá a
   variação em relação ao mês anterior. ORDER BY mes ASC para apresentação
   cronológica e estável.
4. Filtros: nenhum de município/exercício; só o IS NOT NULL para sanitizar
   a data.

Esqueleto:
  WITH mensal AS (
    SELECT EXTRACT(MONTH FROM data_pagamento) AS mes,
           SUM(valor_pago) AS total
    FROM dim_empenho_subempenho
    WHERE data_pagamento IS NOT NULL
    GROUP BY EXTRACT(MONTH FROM data_pagamento)
  )
  SELECT mes, total, total - LAG(total) OVER (ORDER BY mes) AS variacao
  FROM mensal ORDER BY mes ASC""",

    "B27-H01": """Plano de decomposição:
1. Padrão: bucketização por quartil + agregação por bucket. Quartis = NTILE(4)
   ordenado por valor.
2. CTE `q`: leio fato_despesa projetando valor e calculo quartil = NTILE(4)
   OVER (ORDER BY valor ASC, id ASC). O id ASC é tiebreaker — sem ele,
   despesas de valor igual podem cair em quartis diferentes entre execuções,
   mudando o resultado da contagem/soma.
3. Query externa: GROUP BY quartil, COUNT(*) AS qtd, SUM(valor) AS total.
   ORDER BY quartil ASC para listar do 1º ao 4º.
4. Filtros: nenhum. "Divida as despesas em quartis" = todas as despesas.

Esqueleto:
  WITH q AS (
    SELECT valor,
           NTILE(4) OVER (ORDER BY valor ASC, id ASC) AS quartil
    FROM fato_despesa
  )
  SELECT quartil, COUNT(*) AS qtd, SUM(valor) AS total
  FROM q GROUP BY quartil ORDER BY quartil ASC""",

    "B27-H02": """Plano de decomposição:
1. Padrão: rank sobre métrica agregada. Total empenhado por funcao = SUM
   por grupo numa CTE; ranking = RANK() OVER (ORDER BY total DESC) na query
   externa. RANK (não ROW_NUMBER) porque pode haver empate legítimo.
2. CTE `t`: SELECT funcao, SUM(valor) AS total FROM fato_despesa GROUP BY
   funcao. Sem filtros — agrego sobre tudo.
3. Query externa: SELECT funcao, total, RANK() OVER (ORDER BY total DESC)
   AS posicao FROM t. ORDER BY total DESC, funcao ASC: total DESC alinha
   com a posicao, e funcao ASC quebra empate determinístico na exibição.
4. Filtros: nenhum.

Esqueleto:
  WITH t AS (
    SELECT funcao, SUM(valor) AS total
    FROM fato_despesa GROUP BY funcao
  )
  SELECT funcao, total,
         RANK() OVER (ORDER BY total DESC) AS posicao
  FROM t ORDER BY total DESC, funcao ASC""",
}


def rewrite(file_name: str) -> int:
    fp = ROOT / file_name
    data = json.loads(fp.read_text())
    n = 0
    for q in data:
        if q["id"] in NEW_IR:
            q["reasoning"]["intermediate_representation"] = NEW_IR[q["id"]]
            n += 1
    fp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return n


if __name__ == "__main__":
    total = 0
    for f in ("batch_26.json", "batch_27.json"):
        n = rewrite(f)
        print(f"{f}: {n} IR(s) reescrito(s)")
        total += n
    print(f"total: {total}")
    assert total == 4, f"esperava 4, obtive {total}"
