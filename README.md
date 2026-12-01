# CartPole Control Lab

> **Relatório da avaliação N2-1:** [RELATORIO.md](RELATORIO.md) (escolha do ambiente, sensores e atuador, modelagem, controle e comparação).

Bancada de simulação para comparar estratégias de controle do pêndulo invertido sobre carrinho (CartPole). Dois painéis rodam lado a lado com a mesma condição inicial; em cada um você escolhe **Fuzzy**, **PID** ou **Manual** (você mesmo tenta equilibrar), aplica perturbações e acompanha o ângulo em tempo real.

A física é a do `CartPoleEnv` do [Gymnasium](https://gymnasium.farama.org/environments/classic_control/cart_pole/), com força externa para perturbações e sem fim de episódio: a simulação roda até você pausar.

## Como rodar

### Opção 1: executável para Windows (não precisa instalar nada)

1. Baixe o `CartPoleControlLab.exe` na página de **Releases** deste repositório.
2. Execute-o. Ele abre um terminal que sobe o servidor local (FastAPI/uvicorn em `127.0.0.1:8765`) e, em cerca de 5 s, abre a interface no navegador padrão. Se o navegador não abrir, acesse `http://127.0.0.1:8765`.
3. Mantenha o terminal aberto durante o uso: ele hospeda o servidor, e fechá-lo encerra a aplicação.

Requisitos: Windows 10/11 64 bits e um navegador. O Windows pode mostrar o aviso do SmartScreen porque o executável não é assinado: clique em "Mais informações" e "Executar assim mesmo".

### Opção 2: pelo código-fonte (Windows, macOS ou Linux)

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app:app
```

Abra `http://127.0.0.1:8000`. Com [`uv`](https://docs.astral.sh/uv/): `uv venv .venv --python 3.12`, `uv pip install -r requirements.txt` e o mesmo `uvicorn`.

## Como usar

| O quê | Onde / como |
|---|---|
| Iniciar, pausar, reiniciar | Barra de cima. Reiniciar volta os dois painéis à mesma condição inicial (seed 42). |
| Escolher o controlador | Seletor no topo de cada painel: Fuzzy, PID ou Manual. Os parâmetros aparecem logo abaixo e valem na hora. |
| Perturbar | Setas **←** / **→** do teclado ou botões ◀ ▶ na barra de cima. Tipo, intensidade e alvo no painel "Perturbações". |
| Controle manual | Painel A: teclas **A** / **D**. Painel B: **J** / **L**. Ou segure os botões na tela. Com só um painel em manual, os dois pares servem. |
| Editar regras Fuzzy | Botão "Editar regras Fuzzy (5×5)" no painel em modo Fuzzy. Abre uma janela lateral; a simulação continua rodando. `Esc` fecha. |
| Parâmetros físicos | Painel "Modelo mecânico": massas, comprimento do pêndulo, força do atuador, gravidade e comprimento da pista. Clique em "Aplicar"; vale sem reiniciar. |
| Queda / fim da pista | O painel mostra CAIU ou SAIU DA PISTA e o outro continua. Use "Reerguer" ou ligue "Reerguer automaticamente". |
| Velocidade | 1× (tempo real) a 10×. |

### Perturbações

- **Carrinho, força externa:** força em N aplicada por um tempo (padrão 20 N por 0,1 s).
- **Pêndulo, golpe na haste:** variação instantânea da velocidade angular, em rad/s.
- Podem ir nos dois painéis ou em um só. Há também o modo automático, que perturba a cada N segundos com sentido sorteado.
- Cada perturbação aparece como linha vermelha no gráfico.

Com o atuador padrão de 10 N, os controladores padrão aguentam cerca de 20 N × 0,1 s no carrinho e golpes de até ~3 rad/s. Acima disso caem, o que é coerente com a física.

## Controladores

Os controladores automáticos (PID, Fuzzy e Rede Neural) aplicam ±força do atuador (bang-bang, como no CartPole-v1). O manual também permite força zero.

**PID + PD de posição**

```
u = Kp·θ + Ki·∫θ + Kd·θ̇   +   Kx·x + Kv·ẋ
    └─── PID do ângulo ──┘     └ PD da posição ┘
```

O PID mantém o pêndulo em pé; o PD da posição (Kx, Kv) puxa o carrinho de volta ao centro da pista. Sem ele o carrinho deriva até o batente. Padrão: Kp 80, Ki 0, Kd 18, Kx 6, Kv 10.

**Fuzzy (Sugeno de ordem zero)**

- Entradas: ângulo θ e velocidade angular θ̇, com cinco conjuntos cada (NG, NP, Z, PP, PG).
- Saída: tabela de 25 regras com valores de −1 a +1 (positivo empurra para a direita).
- O ângulo que entra nas regras é `θ + peso_x·x + peso_v·ẋ` (padrão 0,08 e 0,02), pelo mesmo motivo do PD de posição.
- O limiar de decisão define a partir de que saída o carrinho é empurrado para a direita.

Os padrões foram sintonizados por simulação (12 condições iniciais, 60 s, empurrões de 20 N a cada 3 s, pista de 4,8 m): o PID não falhou em nenhuma; o Fuzzy falhou em uma.

**Rede Neural (DQN, 0.4.0)**

A rede aprende sozinha, por tentativa e erro (aprendizado por reforço), sem copiar o PID nem o Fuzzy.

- Rede de 4 entradas (x, ẋ, θ, θ̇) → 64 → 64 → 2 saídas: a "nota" (valor Q) de empurrar para a esquerda e para a direita. Ela escolhe a maior.
- DQN com memória de jogadas, rede-alvo e alvo Double DQN, tudo em numpy (sem PyTorch: o executável continua pequeno).
- Cada **treinamento** é uma partida: acaba quando o pêndulo cai (90°, igual à bancada), o carrinho chega ao fim da pista ou completa 10 s. Recompensa por passo = cos θ × (1 − |x| / meia pista): 1 com o pêndulo em pé no centro, menor quanto mais inclinado ou mais longe de 0 m (o setpoint de posição). Assim a rede vê o pêndulo inclinado depois de um empurrão, aprende a trazê-lo de volta e a voltar ao centro da pista.
- O treino roda em 16 simulações ao mesmo tempo, com empurrões aleatórios de ±20 N no carrinho (desligáveis) e, como opção, massas, comprimento e força variando ±20% a cada partida.
- O alvo do aprendizado fica limitado à faixa possível (0 a 100): sem isso, os valores da rede divergiam e ela desaprendia.
- A cada 25 partidas a rede é avaliada sem exploração pela recompensa acumulada (em pé e no centro): metade em partidas calmas de 10 s e, quando o treino é com perturbação, metade com empurrões em partidas de 30 s (sempre a mesma sequência de empurrões, para comparar versões de forma justa). O Play usa os **melhores** pesos já vistos (nota de 0 a 100 na tela), e o treino continua dos últimos.
- Com a física padrão, 500 treinamentos levam cerca de 2 min; 1500, cerca de 6 min (a tela mostra a estimativa).

Na tela: escolha **Rede Neural** no painel e use a seção **Rede neural**:

- **Abrir tela de treinamento**: nº de treinamentos (ex.: 500), perturbação, variar a planta, velocidade (1× tempo real, 4×, Máximo), barra de progresso, grade com as 16 simulações e curva do tempo médio em pé. Durante o treino os painéis A e B ficam pausados. Treinar de novo soma aos treinamentos anteriores.
- **Baixar rede** / **Carregar rede**: arquivo `.npz` (pesos, nº de treinamentos, data e planta do treino). Serve para levar redes de 500, 1000 ou 1500 treinamentos prontas. A pasta [`demos/`](demos/) tem três redes de exemplo.
- **Zerar rede**: recomeça do zero.
- A rede atual fica salva em `%APPDATA%\CartPoleControlLab\rede_dqn.npz` (Windows) ou `~/.cartpole-control-lab/rede_dqn.npz` e volta ao abrir o programa.
- Se a planta atual (massas, comprimento, força, gravidade) for diferente da planta do treino, o painel avisa: a rede só conhece o que treinou.

Redes de demonstração em `demos/` (física padrão, treino com perturbação, um treino contínuo salvo em 500, 1000 e 1500). Avaliação como na bancada: 30 partidas de até 30 s, queda em 90°:

| Rede | Sem perturbação | Distância do centro (calmo) | Com empurrões de ±20 N (a cada ~3 s) |
|---|---|---|---|
| `rede_500.npz` | 30,0 s (100% chegam a 30 s) | 0,10 m | 19,5 s (33%) |
| `rede_1000.npz` | 30,0 s (100%) | 0,07 m | 23,1 s (47%) |
| `rede_1500.npz` | 30,0 s (100%) | 0,07 m | 23,1 s (47%) |
| PID padrão, para comparar | 30,0 s | 0,06 m | 24,8 s |

Em quatro treinos independentes com o termo de posição, a rede terminou a 0,01 a 0,11 m do centro e ficou 20,4 a 23,3 s em pé com empurrões. Na 0.5.0, sem o termo de posição, ela equilibrava parada a até ±1 m do centro. Até a 0.4.1 a partida de treino acabava em 12°: a rede nunca via o pêndulo inclinado, não aprendia a se recuperar e caía a cada empurrão (7,2 s). Redes salvas pela 0.4.x não carregam na 0.5.0 (a entrada da rede mudou): treine de novo ou use as de `demos/`.

## Métricas

Por painel, desde o último reinício: tempo, quedas, saídas de pista, RMS e máximo do ângulo, percentual do tempo dentro de ±12° (limite clássico do CartPole-v1) e posição atual e máxima do carrinho.

## Gerar o executável

Em Windows 10/11 64 bits: `build_windows.bat` (precisa do Python 3.12 com o launcher `py`), ou os comandos com `uv` em [`INSTRUCOES_DISTRIBUICAO.md`](INSTRUCOES_DISTRIBUICAO.md). O resultado é um único arquivo, `dist\CartPoleControlLab.exe`.

## Testes

```bash
pip install -r requirements-dev.txt
pytest -m "not slow"      # ~20 s
pytest -m slow -s         # treino de 1000 partidas (~4,5 min): empurrões e centro da pista
```

## Estrutura

```text
backend/app.py            controladores e servidor (FastAPI + websocket /ws, rotas /nn/download e /nn/upload)
backend/physics.py        física do CartPole (equações do Gymnasium + força externa)
backend/dqn.py            rede neural, Adam, memória de jogadas e agente DQN (numpy)
backend/trainer.py        16 simulações de treino e treinador em segundo plano
tests/                    testes (pytest)
demos/                    redes treinadas de exemplo (.npz)
frontend/                 interface (HTML, CSS e JavaScript puros)
launcher.py               ponto de entrada do executável: sobe o servidor e abre o navegador
CartPoleControlLab.spec   configuração do PyInstaller
build_windows.bat         build do executável
```

O protocolo do websocket e o histórico de mudanças estão em [`CHANGELOG.md`](CHANGELOG.md).
