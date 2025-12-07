import numpy as np
import time

class Movimento:
    def __init__(self, janela=5):
        self.kp_anterior = None
        self.janela = janela
        self.medias = []
        self.calibrado = False
        self.threshold = None
        self.inicio_calibracao = time.time()
        self.duracao_calibracao = 3  # segundos 

        self.media_suavizada = None

    def variacao(self, keypoints):
        if self.kp_anterior is None:
            self.kp_anterior = keypoints
            return 0

        dif = np.linalg.norm(keypoints - self.kp_anterior, axis=1)
        media = np.mean(dif)

        self.kp_anterior = keypoints
        return media

    def filtrar(self, valor):
        # Filtro EMA (Exponential Moving Average)
        if self.media_suavizada is None:
            self.media_suavizada = valor

        alpha = 0.12  # suavização moderada
        self.media_suavizada = alpha * valor + (1 - alpha) * self.media_suavizada
        return self.media_suavizada

    def calibrar(self, valor):
        agora = time.time()

        # guarda valores nos primeiros 3 segundos
        if agora - self.inicio_calibracao <= self.duracao_calibracao:
            self.medias.append(valor)
            return False

        # calcula threshold ideal
        if not self.calibrado and len(self.medias) > 5:
            base = np.mean(self.medias)
            desvio = np.std(self.medias)

            # regra de ouro: threshold = média + 3 * desvio
            self.threshold = base + desvio * 3
            self.calibrado = True
            print(f"\n=== CALIBRAÇÃO COMPLETA ===")
            print(f"Média detectada parado: {base:.5f}")
            print(f"Desvio padrão: {desvio:.5f}")
            print(f"Threshold automático: {self.threshold:.5f}\n")

        return self.calibrado

    def esta_parado(self, keypoints):
        movimento_bruto = self.variacao(keypoints)
        movimento = self.filtrar(movimento_bruto)

        if not self.calibrado:
            self.calibrar(movimento)

        if not self.calibrado:
            return False, movimento   # Durante calibração sempre "movendo"

        esta_parado = movimento < self.threshold
        return esta_parado, movimento
