"""Testes da lógica compartilhada (common.py). Não precisam de vídeo nem de modelo.

Da raiz do repositório:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # common.py, na raiz

from common import MemoriaIoU, ObjetoRastreado, distancia_entre_caixas, iou

CFG = SimpleNamespace(time_to_abandon=10.0, abandon_grace=1.0)


class TestGeometria(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)

    def test_distancia_entre_caixas(self):
        self.assertEqual(distancia_entre_caixas((0, 0, 10, 10), (5, 5, 10, 10)), 0)    # sobrepõem
        self.assertEqual(distancia_entre_caixas((0, 0, 10, 10), (10, 0, 5, 5)), 0)     # se tocam
        self.assertEqual(distancia_entre_caixas((0, 0, 10, 10), (13, 0, 5, 5)), 3)
        self.assertEqual(distancia_entre_caixas((0, 0, 10, 10), (13, 14, 5, 5)), 5)    # diagonal 3-4-5


class TestCronometro(unittest.TestCase):
    def objeto(self):
        o = ObjetoRastreado()
        o.caixa = (0, 0, 10, 10)
        return o

    def test_vira_abandonado_apos_o_tempo(self):
        o = self.objeto()
        alertas = [t for t in range(0, 15) if o.avaliar_abandono(True, float(t), CFG)]
        self.assertEqual(alertas[0], 10)
        self.assertTrue(o.abandonada)

    def test_interrupcao_curta_nao_zera(self):
        o = self.objeto()
        for t in (0.0, 1.0, 2.0):
            o.avaliar_abandono(True, t, CFG)
        o.avaliar_abandono(False, 3.0, CFG)         # menos que abandon_grace (1 s)
        o.avaliar_abandono(True, 3.5, CFG)
        self.assertEqual(o.sozinha_desde, 0.0)

    def test_interrupcao_longa_zera(self):
        o = self.objeto()
        o.avaliar_abandono(True, 0.0, CFG)
        o.avaliar_abandono(False, 1.0, CFG)
        o.avaliar_abandono(False, 2.5, CFG)         # passou de abandon_grace
        self.assertIsNone(o.sozinha_desde)

    def test_estacionaria(self):
        o = self.objeto()
        o.atualizar_parada(0.0, 15.0)
        o.caixa = (5, 0, 10, 10)                    # centro andou 5 px: ainda parada
        o.atualizar_parada(1.0, 15.0)
        self.assertTrue(o.estacionaria(2.0, 2.0))
        o.caixa = (40, 0, 10, 10)                   # andou mais que a tolerância: recomeça
        o.atualizar_parada(3.0, 15.0)
        self.assertFalse(o.estacionaria(4.0, 2.0))


class TestMemoriaIoU(unittest.TestCase):
    def memoria(self):
        return MemoriaIoU(ObjetoRastreado, iou_minimo=0.3, esquecer_apos=5.0, tolerancia_parada=15.0)

    def test_identidade_pela_posicao(self):
        m = self.memoria()
        (_, id1, _), = m.atualizar([(100, 100, 50, 30)], 0.0)
        # Três segundos sem ver a mala, depois ela volta no mesmo lugar: mesmo objeto.
        (_, id2, _), = m.atualizar([(102, 101, 50, 30)], 3.0)
        self.assertEqual(id1, id2)

    def test_esquece_depois_do_prazo(self):
        m = self.memoria()
        m.atualizar([(100, 100, 50, 30)], 0.0)
        m.atualizar([], 6.0)
        self.assertEqual(m.objetos, {})

    def test_pode_criar(self):
        m = self.memoria()
        self.assertEqual(m.atualizar([(0, 0, 10, 10)], 0.0, [False]), [])
        self.assertEqual(m.objetos, {})

    def test_abandonado_nunca_e_esquecido(self):
        m = self.memoria()
        (_, id_, o), = m.atualizar([(0, 0, 10, 10)], 0.0)
        o.abandonada = True
        m.atualizar([], 100.0)
        self.assertIn(id_, m.objetos)


class TestDuplicatas(unittest.TestCase):
    """O mesmo objeto físico em caixas que se sobrepõem, com IoU baixo demais para ligar."""

    def memoria_com_tres_caixas(self):
        m = MemoriaIoU(ObjetoRastreado, 0.3, 5.0, 15.0)
        caixas = [(100, 100, 40, 40), (120, 110, 40, 40), (135, 125, 40, 40)]   # IoU < 0.3 entre si
        self.assertTrue(all(iou(a, b) < 0.3 for a in caixas for b in caixas if a is not b))
        achados = m.atualizar(caixas, 0.0)
        self.assertEqual(len(achados), 3)
        return m, [o for _, _, o in achados]

    def test_descartar_duplicatas(self):
        m, objetos = self.memoria_com_tres_caixas()
        objetos[0].abandonada = True
        m.descartar_duplicatas(objetos[0])
        self.assertEqual(list(m.objetos.values()), [objetos[0]])

    def test_nao_descarta_caixa_distante(self):
        m = self.memoria_com_tres_caixas()[0]
        longe = m.atualizar([(100, 100, 40, 40), (400, 300, 40, 40)], 1.0)
        abandonado = m.objetos[longe[0][1]]
        abandonado.abandonada = True
        m.descartar_duplicatas(abandonado)
        self.assertIn(longe[1][1], m.objetos)       # a caixa em (400, 300) continua lembrada

    def test_sobrepoe_abandonado(self):
        m = self.memoria_com_tres_caixas()[0]
        (_, id_, o), = m.atualizar([(100, 100, 40, 40)], 1.0)
        self.assertFalse(m.sobrepoe_abandonado((120, 110, 40, 40)))
        o.abandonada = True
        self.assertTrue(m.sobrepoe_abandonado((120, 110, 40, 40)))
        self.assertFalse(m.sobrepoe_abandonado((120, 110, 40, 40), exceto=o))
        self.assertFalse(m.sobrepoe_abandonado((400, 300, 40, 40)))


if __name__ == "__main__":
    unittest.main()
