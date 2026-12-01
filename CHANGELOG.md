# Histórico de mudanças

## 0.5.1

- **A rede volta ao centro da pista (0 m é o setpoint).** Na 0.5.0 a recompensa só olhava o ângulo e a rede equilibrava parada a até ±1 m; agora a recompensa é cos θ × (1 − |x| / meia pista) e o carrinho termina a 0,01–0,11 m do centro (PID: 0,06 m), sem perder a recuperação de empurrões (20–23 s de 30).
- Melhores pesos escolhidos pela recompensa acumulada (em pé e no centro), não só pelo tempo em pé.
- Redes de exemplo novas. Redes da 0.5.0 continuam carregando, mas foram treinadas sem o termo de posição.

## 0.5.0

- **A rede aprende a se recuperar de empurrões.** Na bancada, com empurrões de 20 N, passou de 7,2 s para ~20 s de 30 (PID: 24,8 s), e melhora com mais treino.
  - A partida de treino só acaba na queda (90°), como na bancada; antes acabava em 12° e a rede nunca via o pêndulo inclinado.
  - Recompensa por passo = cos θ (antes +1 fixo: ficar torto valia o mesmo que ficar em pé).
  - Escala de entrada do ângulo cobre até 90°.
  - Alvo do aprendizado limitado a 0–100: sem isso os valores da rede divergiam (medido: 300 mil) e ela desaprendia.
  - Melhores pesos escolhidos com partidas de 30 s com empurrões (com 10 s quase toda versão empatava).
- Nota da melhor versão na tela de 0 a 100.
- **Incompatível:** redes salvas pela 0.4.x não carregam (mensagem explica); redes de exemplo novas em `demos/`.

## 0.4.1

- Tela de treinamento: tempo estimado antes de treinar (pelo ritmo medido no último treino), tempo decorrido e quanto falta durante o treino, duração do último treino.
- Correções da revisão: arquivo de rede corrompido ou malformado é recusado com mensagem; erro no treino aparece na tela; recarregar a aba no meio do treino abre a tela de treinamento.

## 0.4.0

- Controlador **Rede Neural** (DQN em numpy): aprende sozinho por tentativa e erro, sem copiar PID ou Fuzzy.
- Tela de treinamento: 16 simulações em paralelo, barra de progresso, curva de aprendizado, velocidade 1×/4×/Máximo, perturbação no treino (ligada por padrão) e opção de variar a planta ±20%.
- Baixar, carregar e zerar a rede; a rede atual fica salva e volta ao abrir. Aviso quando a planta difere da planta do treino.
- Painéis pausam durante o treino.
- Redes de demonstração em `demos/` (500, 1000 e 1500 treinamentos).
- Testes automatizados (`pytest`).

Protocolo novo do websocket:

| Comando | Campos | Efeito |
|---|---|---|
| `train` | `episodes` (1 a 20000), `disturb` (padrão true), `randomize` (padrão false) | Inicia o treino; pausa os painéis |
| `train_cancel` | | Interrompe e mantém o que aprendeu |
| `train_speed` | `value`: `1`, `4` ou `"max"` | Velocidade do treino |
| `nn_reset` | | Zera a rede |
| `controller` | `type: "nn"` | Painel controlado pela rede |

A mensagem `state` ganhou `training` (`running`, `done`, `total`, `speed`, `envs` com 16 × `[x, θ, acabou]`, `curve`, `episodes_total`, `best_score`, `trained`, `meta`) e `nn` (`trained`, `episodes`, `meta`, `plant_mismatch`).

Rotas HTTP: `GET /nn/download` (arquivo `rede_<n>.npz`; 404 sem rede) e `POST /nn/upload` (corpo = arquivo; 400 inválido, 409 durante treino, 413 acima de 5 MB).

## 0.3.3

- Perturbação pelas setas ← / → e botões ◀ ▶ na barra de cima. Manual do painel B passou para J / L.
- Regras Fuzzy numa janela lateral não modal, aberta por botão.
- Ganhos separados em "PID do ângulo" e "PD da posição do carrinho".
- Executável em arquivo único (~27 MB, abre em ~5 s). Se der erro ao iniciar, a janela mostra a mensagem em vez de fechar.

## 0.3.2

- Pista de tamanho fixo (padrão 4,8 m) com batentes; encostar no batente é falha ("SAIU DA PISTA").
- Realimentação de posição nos controladores: PID + Kx·x + Kv·ẋ; Fuzzy com θ + peso_x·x + peso_v·ẋ.

## 0.3.1

- "Restaurar padrão" nos ganhos do PID.
- Editor da tabela de regras Fuzzy 5×5 por painel, com regras ativas destacadas em tempo real.

## 0.3.0

- Painéis configuráveis (Fuzzy, PID ou Manual).
- Perturbações manuais e automáticas (força no carrinho ou golpe no pêndulo).
- Simulação contínua, sem limite de 500 passos; quedas, "Reerguer" e reerguer automático.
- Parâmetros físicos aplicados em tempo real; força do atuador e gravidade configuráveis.
- Correções: sliders do modelo mecânico voltavam ao valor anterior antes de aplicar; limiar Fuzzy zerava a cada reinício; gráfico avançava pausado.

## 0.2.x

- Primeira versão: Fuzzy x PID em duas instâncias do CartPole-v1, geometria e massas configuráveis.

## Protocolo do websocket (`/ws`)

Mensagens JSON com a chave `command`:

| Comando | Campos |
|---|---|
| `start`, `pause` | — |
| `reset` | `seed` |
| `speed` | `value` (1 a 10) |
| `controller` | `panel` (a/b), `type` (fuzzy/pid/manual), `params`: kp, ki, kd, kx, kv, threshold, fx, fv, rules (5×5) |
| `manual` | `panel`, `direction` (−1, 0, 1) |
| `physical_config` | `values`: cart_mass, pole_mass, pole_length, force_mag, gravity, track_length, cart_width, cart_height, pole_thickness |
| `disturb` | `target` (cart/pole), `direction`, `magnitude`, `duration`, `panels` (all/a/b) |
| `auto_disturb` | `enabled`, `interval`, `target`, `magnitude`, `duration` |
| `auto_rise` | `enabled` |
| `rise` | `panel` |

O servidor envia um snapshot de estado a cada 20 ms (`type: "state"`).
