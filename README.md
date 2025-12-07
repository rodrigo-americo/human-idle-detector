# Tempo Parado Detector

Este projeto utiliza visão computacional e estimativa de pose para monitorar se uma pessoa está parada ou em movimento em tempo real através da webcam.

## 📋 Funcionalidades

- **Detecção de Pose**: Utiliza MediaPipe para identificar pontos chave do corpo.
- **Análise de Movimento**: Algoritmo `MovimentoV3` para calcular o nível de movimento e determinar se o sujeito está estático.
- **Timer de Inatividade**: Conta quanto tempo a pessoa permanece parada.
- **Exportação de Dados**: Registra eventos de movimento/parada em um arquivo `events.csv`.
- **Interface Visual**: Exibe o feed da câmera com status (PARADO/MOVIMENTO), nível de calibração e tempo decorrido.
 
## 🛠️ Tecnologias Utilizadas

- Python 3
- OpenCV (`cv2`)
- MediaPipe
- NumPy

## 🚀 Instalação

1. Clone o repositório ou baixe os arquivos.
2. Crie e ative um ambiente virtual (recomendado):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/Mac
   source .venv/bin/activate
   ```
3. Instale as dependências:
   ```bash
   pip install opencv-python mediapipe numpy
   ```

## ▶️ Como Executar

Execute o arquivo principal na raiz do projeto:

```bash
python main.py
```

- Pressione **ESC** para encerrar a aplicação.

## 📂 Estrutura do Projeto

- `main.py`: Script principal que inicializa a webcam e o loop de processamento.
- `detector/`: Contém a lógica de detecção.
  - `pose_detector.py`: Wrapper para o MediaPipe Pose.
  - `movimento_v3.py`: Lógica para análise de movimento e exportação de CSV.
  - `timer.py`: Utilitário para cronometrar o tempo parado.
- `events.csv`: Arquivo gerado com o log das atividades (criado após execução).

## 📊 Calibração

Ao iniciar, o sistema pode passar por uma breve fase de calibração (indicada na tela) para ajustar a sensibilidade de movimento ambiente.

---
Desenvolvido para fins educacionais e de monitoramento.
