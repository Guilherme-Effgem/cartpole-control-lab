# Controlador por rede neural (DQN): desenho

Data: 2026-12-01 · Versão alvo: 0.4.0 · Aprovado pelo Guilherme em 2026-12-01 (com os acréscimos da apresentação)

## Intenção
Acrescentar ao CartPole Control Lab um quarto tipo de controlador, "Rede Neural", que aprende a equilibrar o pêndulo **totalmente sozinho, por tentativa e erro** (aprendizado por reforço). O usuário digita quantos treinamentos quer (ex.: 500), a rede treina e, depois, ao dar Iniciar, o painel que estiver em "Rede Neural" é controlado pelo que ela aprendeu. Serve ao próximo passo do relatório da disciplina (comparar rede neural com PID e Fuzzy nas mesmas condições) e à **apresentação ao professor**: redes já treinadas (500, 1000, 1500) carregadas de arquivo, e, se precisar treinar ao vivo, uma tela de treinamento que mostre várias simulações ao mesmo tempo para não ficar monótono.

## Objetivos
- Novo controlador `nn` selecionável nos painéis A e B, ao lado de Fuzzy, PID e Manual.
- Campo "Nº de treinamentos" + botão Treinar. 1 treinamento = 1 partida (episódio), somando as partidas de todas as simulações paralelas.
- **Tela de Treinamento** própria, separada dos painéis A e B: grade de 16 carrinhos treinando ao mesmo tempo, barra de progresso, curva pequena da duração média das partidas, seletor de velocidade 1× / 4× / Máximo, botão Cancelar.
- Treinar de novo continua de onde a rede parou (os treinamentos se acumulam). Botão "Zerar rede" recomeça do zero.
- **Baixar rede** (arquivo `.npz`) e **Carregar rede** (escolher arquivo), para levar redes de 500, 1000, 1500 treinamentos prontas para a apresentação.
- A rede atual fica salva em disco e é recarregada ao abrir o app.
- Aviso no painel quando a planta atual é diferente da planta com que a rede treinou.

## Não objetivos
- Copiar ou imitar PID/Fuzzy (decisão do Guilherme: a rede aprende sozinha).
- Força contínua: a ação continua binária, ±força do atuador, igual aos outros controladores.
- Várias redes ativas ao mesmo tempo: há uma rede carregada, compartilhada pelos dois painéis (trocar de rede = carregar arquivo).
- Usar os painéis A e B para mostrar o treino.

## Anti-objetivos (seria falha mesmo funcionando)
- Acrescentar torch, tensorflow ou outra biblioteca pesada: o .exe de arquivo único (~27 MB) não pode inchar. Só numpy.
- Tela engasgada ou websocket travado durante o treino.
- Treino que leva vários minutos para 500 partidas na velocidade Máximo num PC comum.

## Restrições
- Python 3.10+ (README), build com 3.12; FastAPI + websocket `/ws`, física em `LabCartPole.step_force()` (`backend/app.py:51`), DT = 0,02 s, ação ±`force_mag`.
- Controladores plugados por `CONTROLLER_TYPES` (`backend/app.py:200`), pela property `Panel.controller` (`app.py:224`, hoje devolve Fuzzy para tudo que não é `pid`: precisa passar a tratar `nn`) e por `Experiment.set_controller` (`app.py:410`).
- Cada websocket cria o próprio `Experiment` (`app.py:548`).
- Frontend JS puro, sem build (`frontend/index.html`, `frontend/app.js`).
- Build PyInstaller arquivo único: o diretório do exe é temporário, então o arquivo da rede não pode ficar ao lado do código.
- O README tem alterações locais não commitadas (instruções de instalação): preservar ao atualizar.

## Abordagens consideradas
| Abordagem | O que é | Por que não / por que sim |
|---|---|---|
| Actor-critic (policy gradient) | Rede que dá a probabilidade de cada ação, ajustada pelo resultado | Só valia pela opção de copiar o PID, descartada; aprende mais devagar por partida e oscila mais |
| **DQN (escolhida)** | Rede que dá uma nota (valor Q) para esquerda e direita; escolhe a maior | Reaproveita jogadas antigas (memória de replay); casa com ação binária; método clássico de CartPole, fácil de explicar no relatório |
| Evolução (neuroevolução) | Sorteia várias redes, fica com as melhores | "Treinamento" viraria geração, não partida; foge do aprendizado por reforço esperado |

Escolha do Guilherme em 2026-12-01: DQN.

## Como funciona
### Episódio de treino
- Física: a configuração física atual no momento do clique em Treinar (da conexão que clicou, copiada).
- Começo: estado inicial aleatório pequeno, como o reset do Gymnasium (±0,05 em cada variável).
- Fim da partida: |θ| > 12° (call do Claude: aprende muito mais rápido que com 90°), saiu da pista, ou 500 passos (10 s).
- Recompensa: +1 por passo em pé; fim por queda ou pista = término (sem valor futuro); fim por tempo = corte (com valor futuro).
- **Perturbação aleatória: ligada por padrão** (decisão do Guilherme), caixa "Treinar com perturbação" para desligar. Valores fixos, sem campos novos (call do Claude): empurrões de até ±20 N × 0,1 s no carrinho em instantes aleatórios (~1 a cada 3 s, como o teste de sintonia do PID).
- **Variar a planta: opção desligada por padrão** (decisão do Guilherme). Ligada, cada partida sorteia massa do carrinho, massa da haste, comprimento e força do atuador em ±20% dos valores atuais. Deixa a rede mais tolerante a mudança de parâmetros, ao custo de precisar de mais treinamentos.

### Simulações paralelas
- 16 ambientes `LabCartPole` independentes (call do Claude), passo a passo juntos: a rede escolhe as 16 ações de uma vez (um lote), as 16 transições vão para a memória de replay. Cada ambiente que termina a partida conta 1 treinamento e reinicia.
- O treino para quando o total de partidas terminadas chega a N (as partidas em andamento nesse momento são descartadas).

### Rede e aprendizado (valores de partida, o construtor pode ajustar)
- Entrada: estado `[x, ẋ, θ, θ̇]` normalizado por escalas fixas. Saída: 2 valores Q (esquerda, direita).
- MLP 4 → 64 → 64 → 2, ReLU, Adam (lr ≈ 1e-3), perda Huber, γ = 0,99.
- Memória de replay ~50 mil transições, lote de 64, atualizações proporcionais aos passos coletados, depois de ~1.000 transições.
- Rede-alvo copiada a cada ~500 atualizações.
- Exploração ε: começa em 1,0 e cai até 0,05, medida em **passos acumulados da rede** (não em fração do N pedido), para que treinar 500 + 500 seja igual a treinar 1000.
- Tudo em numpy, num módulo novo (ex.: `backend/dqn.py`), sem tocar nas classes Fuzzy/PID.
- Pesos: o treino sempre continua dos **últimos** pesos; o Play usa o **melhor** conjunto já visto, medido por uma avaliação curta sem exploração e sem perturbação (ex.: 5 partidas a cada 25 de treino). Motivo: o DQN regride às vezes, e o Play não pode piorar por azar no fim do treino (call do Claude). Zerar rede apaga os dois.

### Velocidade da tela de treinamento
- **1×**: os 16 ambientes andam em tempo real (50 passos/s); dá para ver cada carrinho cair e recomeçar. Treino mais lento.
- **4×**: 200 passos/s.
- **Máximo**: sem limite de ritmo; a grade mostra o estado mais recente de cada ambiente a cada envio (quadros de amostra).
- A tela recebe o estado dos 16 ambientes a ~20 Hz em qualquer velocidade. Padrão: Máximo (call do Claude). A velocidade pode ser trocada durante o treino.

### No Play
- `NNController` lê o estado do painel, roda a rede (melhores pesos) e escolhe a ação de maior Q, sem exploração. Ação → `direction` = ±1, como os outros.
- A tela continua com queda em 90°. Fora dos 12° a rede está fora do que treinou: pode não recuperar perturbações grandes. Limite conhecido, vai no relatório.
- Rede nunca treinada: o seletor deixa escolher, mas o painel mostra "rede não treinada" (ação é call do construtor, desde que fique visível).
- **Aviso de planta diferente**: se massa do carrinho, massa da haste, comprimento, força ou gravidade atuais diferirem dos guardados na rede (tolerância ~1%), o painel em Rede Neural mostra "rede treinada com outra planta" e os valores do treino. Com "variar a planta" ligado no treino, o aviso considera a faixa de ±20%.

### Interface
- Na tela principal, seção "Rede neural": rede carregada (nº de treinamentos, data, planta do treino), botões Abrir tela de treinamento, Baixar rede, Carregar rede, Zerar rede.
- **Tela de Treinamento** (vista própria na mesma página, como uma aba; call do Claude): campo Nº de treinamentos (padrão 500), caixas "Treinar com perturbação" (ligada) e "Variar a planta" (desligada), seletor de velocidade, Treinar, Cancelar, Voltar. Abaixo: grade 4×4 de mini carrinhos (cor muda quando o carrinho cai), barra "Partida X de N", curva da duração média por partida (média móvel) e o total acumulado da rede.
- Ao iniciar o treino, os painéis A e B pausam automaticamente (decisão do Guilherme). Ao terminar, não retomam sozinhos: o usuário dá Iniciar.

### Backend e protocolo
- Rede e treinador são **globais no processo** (objeto único com lock), fora do `Experiment` de cada conexão (call do Claude). Recarregar a aba não cancela o treino: a aba nova volta a ver o progresso.
- Treino numa thread, fora do laço de 50 Hz; como os painéis ficam pausados, não há disputa de CPU com a animação principal. Cancelar interrompe e mantém o que já foi aprendido (e salva).
- Comandos websocket novos: `train {episodes, disturb, randomize}`, `train_cancel`, `train_speed {speed}`, `nn_reset`. `controller` aceita `"nn"`.
- Mensagem de treino a ~20 Hz: `training: {running, done, total, speed, envs: [[x, θ, caiu?] × 16], curve: [...], episodes_total}`.
- **Arquivo da rede (`.npz`)**: pesos melhores e últimos, estado do Adam opcional, passos e partidas acumulados, data, planta do treino, se treinou com perturbação/variação. Baixar: rota HTTP `GET /nn/download` (nome sugerido `rede_<partidas>.npz`). Carregar: `POST /nn/upload` com o arquivo; valida formato e tamanhos antes de aceitar; recusa durante treino.
- Persistência automática: `%APPDATA%\CartPoleControlLab\rede_dqn.npz` no Windows, `~/.cartpole-control-lab/rede_dqn.npz` fora dele. Salva ao fim (ou cancelamento) de cada treino, ao carregar e ao Zerar; carrega ao iniciar o servidor.

## Critério de aceite
- Com a física padrão e perturbação ligada, 500 partidas em velocidade Máximo levam no máximo ~2 min num PC comum.
- Meta, não trava: a rede (melhores pesos) com ≥ 500 partidas segura o pêndulo os 10 s, média ≥ 450 de 500 passos em 20 partidas de avaliação sem exploração, semente fixa. Se não chegar, usar Double DQN ou mais atualizações por passo, sem passar dos ~2 min.
- A tela de treinamento anima os 16 carrinhos sem travar em qualquer velocidade.
- Baixar uma rede, zerar, carregar o arquivo: o Play se comporta igual a antes de zerar.
- Fechar e abrir o app mantém a rede atual.
- Mudar a planta mostra o aviso; voltar ao padrão tira.
- O .exe continua de arquivo único e sem bibliotecas novas.
- README e CHANGELOG atualizados (comandos e rotas novos); `RELATORIO.md:35` ajustado: a rede aprende sozinha, não com dados dos controladores.

## Fica para o construtor
- Escalas de normalização, hiperparâmetros finos, semente, proporção de atualizações por passo.
- Comportamento exato do painel com rede não treinada.
- Layout fino da seção e da tela de treinamento, seguindo o estilo atual.
- Como desenhar os mini carrinhos (canvas único ou 16 canvas).
