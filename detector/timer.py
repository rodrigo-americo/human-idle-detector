import time

class TimerParado:
    def __init__(self):
        self.ultimo_mov = time.time()
        self.tempo_parado = 0

    def atualizar(self, esta_parado):
        if esta_parado:
            self.tempo_parado = time.time() - self.ultimo_mov
        else:
            self.ultimo_mov = time.time()
            self.tempo_parado = 0

        return self.tempo_parado
 