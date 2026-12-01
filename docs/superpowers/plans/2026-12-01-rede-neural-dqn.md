# Controlador por rede neural (DQN) · Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Controlador "Rede Neural" (DQN em numpy) que aprende sozinho por tentativa e erro numa tela de treinamento com 16 simulações paralelas, com baixar/carregar rede e aviso de planta diferente.

**Architecture:** A física sai de `backend/app.py` para `backend/physics.py` (para o treino usar sem importar o FastAPI). `backend/dqn.py` tem a rede, o Adam, a memória de replay e o agente, sem saber nada de CartPole. `backend/trainer.py` tem as 16 simulações de treino e o `Trainer` global (thread, progresso, velocidade, melhores pesos, persistência). `backend/app.py` liga tudo: `NNController`, comandos websocket, rotas `/nn/download` e `/nn/upload`, pausa dos painéis durante o treino. O frontend ganha a seção "Rede neural" e a tela de treinamento.

**Tech Stack:** Python 3.10+ (build 3.12), numpy, FastAPI/uvicorn, gymnasium; pytest + httpx só para testes; JS puro + canvas.

**Spec:** `docs/superpowers/specs/2026-12-01-rede-neural-dqn-design.md`

## Global Constraints
- Nenhuma dependência nova em `requirements.txt`. Só numpy para a rede. Testes: `requirements-dev.txt` com `pytest` e `httpx` (fora do build).
- Upload sem `python-multipart` (não instalado): corpo cru da requisição (`await request.body()`).
- Ação continua binária: `direction` ∈ {-1, +1} × `force_mag`.
- Episódio de treino: fim com |θ| > 12° (`BENCH_ANGLE`), saída da pista, ou 500 passos (truncado). Recompensa +1 por passo.
- 16 simulações paralelas; 1 treinamento = 1 partida terminada.
- Perturbação no treino ligada por padrão: ±20 N × 0,1 s (5 passos) no carrinho, em média 1 a cada 3 s (prob. por passo = 0,02/3).
- "Variar a planta" desligada por padrão: ±20% em `cart_mass`, `pole_mass`, `pole_length`, `force_mag`, sorteado por partida.
- ε de 1,0 a 0,05, medido em transições acumuladas da rede.
- Play usa os melhores pesos (avaliação de 5 partidas sem exploração e sem perturbação a cada 25 partidas de treino); o treino continua dos últimos.
- Arquivo da rede: `%APPDATA%\CartPoleControlLab\rede_dqn.npz` no Windows, `~/.cartpole-control-lab/rede_dqn.npz` fora dele; variável `CARTPOLE_LAB_DATA_DIR` sobrescreve a pasta (testes).
- Aviso de planta: tolerância relativa 1% em `cart_mass`, `pole_mass`, `pole_length`, `force_mag`, `gravity`; com treino em "variar a planta", faixa de ±20% nas quatro primeiras.
- Velocidade de treino: `1` (50 passos de lote/s), `4` (200/s), `"max"` (sem espera). Padrão `"max"`.
- Durante o treino, os painéis A e B ficam pausados e não retomam sozinhos.
- Textos da interface em português, sem o travessão "—".
- Versão `0.4.0`. README tem alteração local não commitada: preservar.

## Review Focus
1. Arquivo `.npz` corrompido, de outro formato ou com tamanhos errados no Carregar → resposta 400 com mensagem, rede atual intacta. (Testes em Task 2 e Task 5.)
2. Recarregar a aba no meio do treino → conexão nova recebe `training.running = true` e o progresso; painéis seguem pausados. (Task 5.)
3. Planta nos limites (força 1 N, haste 3 m, carrinho 10 kg) → treino termina sem NaN nos pesos. (Task 3.)
4. Iniciar (Play) durante o treino → ignorado, painéis não andam. (Task 5.)
5. Nº de treinamentos inválido (0, negativo, texto, 10⁹) → limitado a 1..20000, sem exceção. (Task 5.)

---

### Task 0: Ramo, dependências de teste e mover a física

**Files:**
- Create: `backend/physics.py`, `requirements-dev.txt`, `pytest.ini`, `tests/test_physics.py`
- Modify: `backend/app.py:14,37-82` (remove `LabCartPole`, importa de `backend.physics`)

**Interfaces:**
- Produces: `backend.physics.LabCartPole` (mesma classe, `step_force(force) -> np.ndarray`, `apply_physics(config)`); `PLANT_KEYS = ("cart_mass", "pole_mass", "pole_length", "force_mag", "gravity")`.

- [ ] **Step 1:** `git switch -c feat/rede-neural`. Criar `requirements-dev.txt` (`-r requirements.txt`, `pytest>=8`, `httpx>=0.27`) e instalar: `uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt`. `pytest.ini`: `testpaths = tests`, marcador `slow`.
- [ ] **Step 2: Teste** `tests/test_physics.py::test_step_force_matches_gymnasium`: com `apply_physics(Experiment.DEFAULT_CONFIG)` e estado `[0, 0, 0.05, 0]`, `step_force(10.0)` dá o mesmo estado que `CartPoleEnv.step(1)` do Gymnasium com o mesmo estado (atol 1e-12).
- [ ] **Step 3:** Rodar `.venv\Scripts\python.exe -m pytest tests/test_physics.py -v` → FAIL (módulo não existe).
- [ ] **Step 4:** Mover `LabCartPole` para `backend/physics.py` sem mudar o corpo; `app.py` faz `from backend.physics import LabCartPole`.
- [ ] **Step 5:** Rodar o teste → PASS. Subir o app (`.venv\Scripts\python.exe -m uvicorn backend.app:app`) e conferir que `/` abre.
- [ ] **Step 6:** Commit `refactor: física em backend/physics.py e base de testes` (só os arquivos acima e o spec/plano em `docs/superpowers/`; não incluir `README.md`).

### Task 1: Rede, Adam e memória de replay

**Files:**
- Create: `backend/dqn.py`, `tests/test_dqn.py`

**Interfaces:**
- Produces:
  - `STATE_SCALE = np.array([2.4, 3.0, 0.21, 3.5])`; `normalize(states: np.ndarray) -> np.ndarray` (divide por `STATE_SCALE`, aceita (4,) ou (n,4)).
  - `class QNetwork(rng: np.random.Generator, sizes=(4, 64, 64, 2))`: `params: list[np.ndarray]` (W1,b1,W2,b2,W3,b3, init He), `forward(x) -> np.ndarray (n,2)`, `forward_backward(x, actions, targets) -> tuple[float, list[np.ndarray]]` (perda Huber δ=1 só na ação tomada, média do lote; devolve gradientes na ordem de `params`), `copy_from(other)`, `clone() -> QNetwork`.
  - `class Adam(params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8)`: `step(grads)` atualiza os arrays de `params` no lugar.
  - `class ReplayBuffer(capacity: int, rng)`: `add_batch(s, a, r, s2, done)` (arrays com n linhas; `done` = término real, não truncamento), `sample(batch) -> tuple[5 arrays]`, `__len__`. Buffer circular.

- [ ] **Step 1: Testes**
  - `test_forward_shape`: `QNetwork(rng).forward(np.zeros((7,4))).shape == (7,2)`.
  - `test_gradients_match_finite_differences`: para um lote de 5 estados aleatórios, gradiente de `W1[0,0]` e `b3[1]` igual à diferença finita (h=1e-5, rtol 1e-4).
  - `test_adam_fits_constant_target`: 300 passos de Adam com `targets=2.0` na ação 1 → `forward(x)[:,1]` em 2.0 ± 0.05.
  - `test_replay_wraps_and_samples`: capacidade 10, 25 transições → `len == 10`; `sample(4)` devolve arrays com 4 linhas e só valores das últimas 10.
- [ ] **Step 2:** `pytest tests/test_dqn.py -v` → FAIL (import).
- [ ] **Step 3:** Implementar em `backend/dqn.py` (ReLU nas ocultas, saída linear, float64).
- [ ] **Step 4:** `pytest tests/test_dqn.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: rede MLP, Adam e memória de replay em numpy`.

### Task 2: Agente DQN e arquivo da rede

**Files:**
- Modify: `backend/dqn.py`, `tests/test_dqn.py`

**Interfaces:**
- Consumes: Task 1.
- Produces: `class DQNAgent(seed: int = 0)` com constantes `GAMMA=0.99, LR=1e-3, BATCH=64, BUFFER=50_000, WARMUP=1_000, TARGET_SYNC=500, EPS_START=1.0, EPS_END=0.05, EPS_DECAY=20_000` (transições), `UPDATES_PER_BATCH=4`:
  - atributos `online`, `target`, `best: QNetwork | None`, `best_score: float` (passos médios), `transitions: int`, `episodes: int`, `meta: dict`.
  - `epsilon() -> float` (linear em `transitions`).
  - `act_batch(states: np.ndarray, explore: bool = True) -> np.ndarray[int]` (0 = esquerda, 1 = direita).
  - `observe(s, a, r, s2, done)`: grava no replay, soma `transitions += len(s)` e roda `UPDATES_PER_BATCH` atualizações quando `len(replay) >= WARMUP`; rede-alvo sincroniza a cada `TARGET_SYNC` atualizações. Alvo Double DQN: ação de `online(s2)`, valor de `target(s2)`; `r + GAMMA * (1 - done) * Q`.
  - `greedy_direction(state: np.ndarray) -> int` (±1, usa `best` se existir, senão `online`).
  - `trained -> bool` (`episodes > 0`).
  - `to_bytes() -> bytes` (np.savez com `format_version=1`, pesos `online_*`, `best_*` se houver, `transitions`, `episodes`, `best_score`, `meta` em JSON).
  - `DQNAgent.from_bytes(data: bytes) -> DQNAgent`; `ValueError("arquivo de rede inválido: ...")` para arquivo ilegível, `format_version` diferente, chave faltando ou shape diferente de `sizes`.
  - O replay e o Adam não vão para o arquivo; ao carregar, `target` = cópia de `online`.

- [ ] **Step 1: Testes**
  - `test_epsilon_decays_by_transitions`: `transitions=0 → 1.0`; `10_000 → 0.525`; `40_000 → 0.05`.
  - `test_learns_one_step_terminal_value`: 2.000 transições de estado fixo, ação 1, `r=1`, `done=1` → `online.forward(s)[0,1]` em 1.0 ± 0.1.
  - `test_greedy_uses_best`: `best` com viés forçando ação 0 e `online` forçando 1 → `greedy_direction == -1`.
  - `test_bytes_roundtrip`: agente com `episodes=500`, `meta={"plant": {...}}` → `from_bytes(to_bytes())` dá mesmas saídas (atol 0), mesmos `episodes`, `transitions`, `meta`.
  - `test_from_bytes_rejects_garbage`: `b"abc"`, npz sem `online_W1`, npz com `online_W1` de shape (3,64), `format_version=2` → `ValueError` em todos.
- [ ] **Step 2:** `pytest tests/test_dqn.py -v` → FAIL nos novos.
- [ ] **Step 3:** Implementar `DQNAgent`.
- [ ] **Step 4:** `pytest tests/test_dqn.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: agente DQN (Double DQN) com arquivo .npz`.

### Task 3: Simulações paralelas de treino

**Files:**
- Create: `backend/trainer.py`, `tests/test_trainer.py`

**Interfaces:**
- Consumes: `LabCartPole`, `PLANT_KEYS`.
- Produces:
  - Constantes `N_ENVS=16`, `TRAIN_FAIL_ANGLE = 12*pi/180`, `MAX_STEPS=500`, `DT=0.02`, `DISTURB_FORCE=20.0`, `DISTURB_STEPS=5`, `DISTURB_PROB = DT/3.0`, `RANDOMIZE=0.2`.
  - `class VecCartPole(n: int, plant: dict, track_half: float, disturb: bool, randomize: bool, rng)`:
    - `states: np.ndarray (n,4)`; `fallen_flash: np.ndarray[bool] (n,)` (True no passo em que a partida acabou, para a tela).
    - `step(actions) -> tuple[next_states, rewards, terminated, finished, lengths]`: aplica `±force_mag` + pulso ativo; `terminated` = |θ| > 12° ou |x| ≥ `track_half`; `finished` = terminated ou passos == 500; `lengths` = passos da partida (válido onde `finished`). `next_states` é o estado antes do reinício; os ambientes terminados reiniciam (estado ±0,05 uniforme, nova planta se `randomize`).
    - `plants: list[dict]` (planta atual de cada ambiente).
  - `evaluate(agent, plant, track_half, episodes=5, seed=0) -> float`: média de passos (máx. 500) com `act_batch(explore=False)` usando `online`, sem perturbação.

- [ ] **Step 1: Testes**
  - `test_terminates_at_12_degrees`: estado θ = 0.2 e θ̇ = 2 → `terminated` em ≤ 3 passos e `fallen_flash` verdadeiro naquele passo.
  - `test_track_end_terminates`: x = track_half − 0.001, ẋ = 1 → terminated.
  - `test_truncates_at_500`: forçar estado zerado sem gravidade (`gravity` não pode ser 0 pelos limites: usar planta direta com `gravity=1e-9` e ações alternadas) → `finished` e não `terminated` no passo 500, `lengths == 500`.
  - `test_disturbance_changes_trajectory`: mesma semente, `disturb=True` vs `False`, ações iguais, 200 passos → estados diferentes.
  - `test_randomize_within_20_percent`: 50 reinícios → cada chave em `PLANT_KEYS[:4]` dentro de ±20% da base; `gravity` igual.
  - `test_extreme_plant_no_nan` (Review Focus 3): planta `force_mag=1, pole_length=3, cart_mass=10`, 2.000 passos aleatórios → `np.isfinite(states).all()`.
- [ ] **Step 2:** `pytest tests/test_trainer.py -v` → FAIL.
- [ ] **Step 3:** Implementar (laço Python sobre os 16 `LabCartPole`; sem vetorizar a física).
- [ ] **Step 4:** `pytest tests/test_trainer.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: 16 simulações paralelas para o treino`.

### Task 4: Trainer global (thread, progresso, melhores pesos, persistência)

**Files:**
- Modify: `backend/trainer.py`, `tests/test_trainer.py`

**Interfaces:**
- Consumes: Tasks 2 e 3.
- Produces:
  - `default_data_dir() -> Path` (regra de pasta das Global Constraints).
  - `class Trainer(data_dir: Path)`: carrega `data_dir/rede_dqn.npz` no construtor se existir (erro ao carregar: começa zerado, sem exceção).
    - `agent: DQNAgent`, `running: bool`.
    - `start(episodes: int, plant: dict, track_half: float, disturb: bool = True, randomize: bool = False) -> bool`: `False` se já rodando; limita `episodes` a 1..20000; grava em `agent.meta` `{"plant": {k: plant[k] for k in PLANT_KEYS}, "disturb", "randomize", "date": ISO}` ao terminar; roda numa `threading.Thread(daemon=True)`.
    - `cancel()`: para no próximo passo de lote; mantém o aprendido e salva.
    - `set_speed(speed: int | str)`: aceita `1`, `4`, `"max"`; outro valor ignorado.
    - `reset_network()`: agente novo, apaga melhores, salva. Ignorado durante treino.
    - `export_bytes() -> bytes`; `load_bytes(data: bytes)`: `RuntimeError` se rodando, `ValueError` de `from_bytes` passa adiante; salva em disco ao aceitar.
    - `wait(timeout: float) -> bool` (para testes).
    - `status() -> dict` com chaves `running, done, total, speed, envs, curve, episodes_total, best_score, trained, meta`. `envs` = lista de 16 `[x, theta, fallen]` arredondados a 3 casas; `curve` = até 200 pontos da média móvel (20) da duração em segundos de cada partida desta sessão de treino.
  - Avaliação de melhores pesos: a cada 25 partidas terminadas e no fim, `evaluate(...)` na planta base; se `>= best_score`, `best = online.clone()`. Sem `best` ao fim (treino curto), `best = online.clone()`.
  - Ritmo: speed 1 → espera para 50 passos de lote/s; 4 → 200/s; max → `time.sleep(0)` a cada passo (cede o GIL).
  - `plant_mismatch(config: dict, meta: dict) -> bool` (regra das Global Constraints; `False` se `meta` sem planta).

- [ ] **Step 1: Testes** (todos com `Trainer(tmp_path)`)
  - `test_short_training_counts_episodes`: `start(32, DEFAULT_PLANT, 2.2)`, `wait(60)` → `agent.episodes == 32`, `status()["done"] == 32`, `running False`, `(tmp_path/"rede_dqn.npz").exists()`.
  - `test_training_accumulates`: 32 + 32 → `episodes == 64` e `transitions` maior que depois do primeiro.
  - `test_start_while_running_returns_false`.
  - `test_cancel_keeps_progress`: `start(5000)`, cancelar depois de `done >= 16` → termina em ≤ 5 s, `episodes >= 16`, arquivo salvo.
  - `test_reset_network`: depois de treinar, `reset_network()` → `trained False`, `best is None`.
  - `test_reload_from_disk`: treinar 32, novo `Trainer(tmp_path)` → `episodes == 32` e mesma `greedy_direction` para 10 estados.
  - `test_load_bytes_rejects_during_training` → `RuntimeError`; `test_load_bytes_invalid_keeps_agent` → `ValueError` e `episodes` inalterado.
  - `test_status_shape`: durante treino, `len(envs) == 16`, cada item com 3 valores.
  - `test_plant_mismatch`: igual → False; `force_mag` +2% → True; com `meta.randomize` e +15% → False; +25% → True; `meta` vazia → False.
  - `test_learns_to_balance` (`@pytest.mark.slow`, meta da spec): `start(500, DEFAULT_PLANT, 2.2, disturb=True)`, `wait(180)`; medir tempo; `evaluate` com `best` em 20 partidas (semente 123) → imprime média e tempo; `assert` média ≥ 450 e tempo ≤ 120 s. Se falhar, ajustar hiperparâmetros (`UPDATES_PER_BATCH`, `EPS_DECAY`, `LR`) até passar, sem passar dos 120 s.
- [ ] **Step 2:** `pytest tests/test_trainer.py -v -m "not slow"` → FAIL.
- [ ] **Step 3:** Implementar `Trainer` (estado compartilhado protegido por `threading.Lock`; `status()` copia sob o lock).
- [ ] **Step 4:** `pytest tests/test_trainer.py -v -m "not slow"` → PASS. Depois `pytest -m slow -s` → PASS (anotar média e tempo no commit).
- [ ] **Step 5:** Commit `feat: treinador DQN global com melhores pesos e persistência`.

### Task 5: Integração no app (controlador, comandos, rotas, pausa)

**Files:**
- Modify: `backend/app.py`
- Create: `tests/test_app.py`

**Interfaces:**
- Consumes: Task 4.
- Produces:
  - `TRAINER = Trainer(default_data_dir())` no nível do módulo. Testes: `CARTPOLE_LAB_DATA_DIR` aponta para `tmp_path` antes de importar `backend.app` (fixture com `monkeypatch.setenv` + `importlib.reload`).
  - `class NNController`: `reset()`; `compute(theta, theta_dot, dt, x, x_dot) -> tuple[int, float]` → `(TRAINER.agent.greedy_direction(state), 0.0)` se treinada; `(0, 0.0)` se não (força zero).
  - `CONTROLLER_TYPES = ("fuzzy", "pid", "manual", "nn")`; `Panel.controller` devolve `self.nn` para `"nn"`.
  - `Panel.snapshot()` sem mudança; `Experiment.snapshot()` ganha `"training": TRAINER.status()` e `"nn": {"trained", "episodes", "meta", "plant_mismatch": plant_mismatch(self.config, meta)}`.
  - Comandos em `Experiment.handle`: `train` (`episodes`, `disturb` padrão True, `randomize` padrão False; `episodes` não numérico → 500; limita 1..20000; chama `TRAINER.start(..., self.config, track_half)` e `self.running = False`), `train_cancel`, `train_speed` (`value`: 1, 4 ou "max"), `nn_reset`. `start` é ignorado enquanto `TRAINER.running`.
  - Laço `simulator`: só chama `advance()` se `experiment.running and not TRAINER.running`; se `TRAINER.running`, força `experiment.running = False`.
  - `GET /nn/download` → bytes de `export_bytes()`, `application/octet-stream`, `Content-Disposition: attachment; filename="rede_<episodes>.npz"`; 404 `{"detail": "rede não treinada"}` se não treinada.
  - `POST /nn/upload` → corpo cru, máx. 5 MB (413); 409 durante treino; 400 com a mensagem do `ValueError`; 200 `{"episodes": n}`.
  - `VERSION = "0.4.0"`.

- [ ] **Step 1: Testes** (`TestClient`)
  - `test_nn_controller_untrained_applies_no_force`: `controller` a=nn, `start`, receber 5 estados → `panels.a.control_force == 0` e `nn.trained False`.
  - `test_train_pauses_panels_and_reports`: `start`, depois `train {episodes: 32}` → próximos estados com `running False`, `training.running True` em algum momento, depois `training.running False` e `nn.episodes == 32`.
  - `test_start_ignored_while_training` (Review Focus 4): `train 2000`, `start` → `running False` e `panels.a.time` não avança; `train_cancel` no fim.
  - `test_new_connection_sees_training` (Review Focus 2): conexão 1 manda `train 2000`, fecha; conexão 2 recebe `training.running True`; cancelar.
  - `test_episodes_clamped` (Review Focus 5): `train` com `0`, `-5`, `"abc"`, `1e9` → sem exceção; `training.total` em 1, 1, 500, 20000 (cancelar cada um).
  - `test_download_upload_roundtrip`: treinar 32, baixar, `nn_reset`, subir os bytes → 200 `{"episodes": 32}`; `nn.episodes == 32`.
  - `test_upload_garbage_400` (Review Focus 1): `b"lixo"` → 400; rede anterior intacta.
  - `test_download_untrained_404`.
  - `test_plant_mismatch_flag`: treinar 32, `physical_config {force_mag: 15}` → `nn.plant_mismatch True`; voltar a 10 → False.
- [ ] **Step 2:** `pytest tests/test_app.py -v` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** `pytest -m "not slow" -v` (tudo) → PASS.
- [ ] **Step 5:** Commit `feat: controlador Rede Neural, comandos de treino e baixar/carregar rede`.

### Task 6: Interface (seção Rede neural e tela de treinamento)

**Files:**
- Modify: `frontend/index.html`, `frontend/app.js`, `frontend/styles.css` (e `?v=` dos arquivos para 0.4.0)

**Interfaces:**
- Consumes: mensagem `state` com `training` e `nn`; comandos `train`, `train_cancel`, `train_speed`, `nn_reset`; rotas `/nn/download`, `/nn/upload`.
- Produces (ids):
  - Seletores `#aController`/`#bController` ganham `<option value="nn">Rede Neural</option>`; `CTRL_NAMES.nn = "Rede Neural"`; bloco `.param-block[data-for="nn"]` em cada painel com o resumo da rede, "Rede não treinada" quando `!nn.trained` e o aviso "Rede treinada com outra planta" + valores de `nn.meta.plant` quando `nn.plant_mismatch`.
  - Seção `#nnSection` na tela principal: texto `#nnInfo` (treinamentos, data, planta), botões `#nnOpenTrain`, `#nnDownload` (link para `/nn/download`, desabilitado sem rede), `#nnUpload` + `<input type="file" accept=".npz" hidden id="nnFile">` (envia com `fetch("/nn/upload", {method: "POST", body: file})`, mostra o erro do servidor), `#nnReset` (com `confirm`).
  - Tela `#trainView` (some com o conteúdo principal ao abrir; `#trainBack` volta): `#trainEpisodes` (padrão 500), `#trainDisturb` (marcado), `#trainRandomize` (desmarcado), `#trainSpeed` (1×, 4×, Máximo; padrão Máximo; troca durante o treino manda `train_speed`), `#trainStart`, `#trainCancel`, barra `#trainProgress` com texto "Partida X de N", `#trainGrid` (canvas único, grade 4×4 de mini carrinhos com pista; carrinho fica vermelho por ~0,3 s quando `fallen`), `#trainCurve` (canvas: duração média em s, eixo 0 a 10 s), `#trainTotal` (total acumulado e melhor avaliação).
  - Ao abrir a tela de treinamento ou iniciar o treino, o botão Iniciar da tela principal fica desabilitado enquanto `training.running`.

- [ ] **Step 1:** Implementar HTML, CSS e JS no estilo atual.
- [ ] **Step 2: Verificação no navegador** (Playwright): subir o app, abrir `/`, selecionar Rede Neural no painel A (vê "Rede não treinada"), abrir a tela de treinamento, treinar 100 em Máximo (barra chega a 100 de 100, grade anima, curva sobe), voltar, dar Iniciar com painel A em Rede Neural, baixar a rede, zerar, carregar o arquivo baixado, mudar força para 15 N (aviso aparece). Testar também 1× por alguns segundos (carrinhos em tempo real). Capturas de tela de cada etapa; console sem erros.
- [ ] **Step 3:** Commit `feat: tela de treinamento e seção Rede neural`.

### Task 7: Documentação, build e redes de demonstração

**Files:**
- Modify: `README.md` (preservar alteração local já existente), `CHANGELOG.md`, `RELATORIO.md:35`, `CartPoleControlLab.spec` (`hiddenimports` += `backend.physics`, `backend.dqn`, `backend.trainer`)

- [ ] **Step 1:** README: seção 0.4.0 (controlador Rede Neural, tela de treinamento, comandos `train`/`train_cancel`/`train_speed`/`nn_reset`, rotas `/nn/download` e `/nn/upload`, onde a rede fica salva, `requirements-dev.txt` e `pytest -m "not slow"`). CHANGELOG 0.4.0. `RELATORIO.md:35`: a rede aprende sozinha por reforço (DQN), sem dados dos controladores.
- [ ] **Step 2:** Gerar o .exe (comandos `uv` de `INSTRUCOES_DISTRIBUICAO.md`); conferir: arquivo único, tamanho próximo de 27 MB, abre, treina 100 e salva em `%APPDATA%\CartPoleControlLab`.
- [ ] **Step 3:** Gerar as redes de demonstração `rede_500.npz`, `rede_1000.npz`, `rede_1500.npz` (física padrão, perturbação ligada; treino contínuo, baixando em 500, 1000 e 1500) em `demos/` e anotar no README a média de avaliação de cada uma.
- [ ] **Step 4:** `pytest -v` (inclui slow) → PASS. Commit `docs: 0.4.0, redes de demonstração e build`.
