# Verilog Character Model

A neural network that writes Verilog one character at a time. I trained it in PyTorch on my laptop GPU (an NVIDIA RTX PRO 500 Blackwell) on 20 MB of Verilog that I sourced from open-source projects.

| Result | Value |
|---|---|
| Model | 256 characters in → 256 → 256 → 98 outputs (6.5M parameters) |
| Training | 30,000 steps × 512 examples, about 10–12 minutes on the GPU |
| Test loss on unseen Verilog | **about 1.1** (random guessing is 4.58) |
| What that means | on code it has never seen, it narrows each next character down to about 3 likely choices |

The model is a plain multilayer perceptron (MLP).

---

## Autocomplete window

**[Try it in your browser](https://eshooper2008-cyber.github.io/verilog-char-models/)**: no install, nothing to download. The model runs right in the web page. If you've never written Verilog, press **Load example** to start from a small counter.
There is also a [mistake checker](#mistake-checker) that highlights spots where the model thinks you made a typo.

I made a small window for trying the model live. You type Verilog into the top box, and after every key press the bottom shows the model's 5 most likely next characters with their probabilities. Spaces, new lines and tabs show up as `' '`, `'\n'` and `'\t'`, and the end-of-module separator shows up as `'\x00'`. Each key press needs one pass through the model, so the suggestions update instantly.

### Where it is very confident: syntax and names it has already seen

Keywords are almost certain. After `modul` it gives `e` 100%:

![modul -> e 100%](images/autocomplete_keyword.png)

It also remembers names from earlier in the same module. The clock was declared as `clk`, so after `posedge cl` it gives `k` 97%:

![posedge cl -> k 97%](images/autocomplete_known_name.png)

### Where it is unsure: naming and design choices

Picking a module name is up to the designer, so after `module ` the guesses are spread out (`c` 14%, `s` 11%, `a` 10%...):

![module -> spread out](images/autocomplete_module_name.png)

Same for a new port name. After the second `input wire ` no single choice goes above 17%:

![input wire -> spread out](images/autocomplete_signal_name.png)

Bus widths are a design choice too. After `output reg [` it likes `3` (as in `[31:0]`) at 57%, but `2`, `1`, `7` and `0` are all still possible:

![output reg [ -> 3 57%](images/autocomplete_bus_width.png)

### After `endmodule`: the `\0` separator

Every module in the training data ends with a `\0`, so the model learned where modules stop. After `endmodule` it wants a new line (97%):

![endmodule -> newline 97%](images/autocomplete_endmodule.png)

After that new line it predicts the `\0` separator at 99%. It knows the module is finished:

![endmodule newline -> \0 99%](images/autocomplete_null.png)

---

## Mistake checker

**[Try the checker in your browser](https://eshooper2008-cyber.github.io/verilog-char-models/check.html)**

The same model can check code too. You paste in a module and press Check. For every character, the model predicts what should come next from everything before it. If it was at least 90% sure of one character and you wrote a different one, that character turns red. The list underneath shows what it expected. You can set the cut-off to 80, 95 or 99% instead.

If you don't know Verilog, press **Load example**. It loads the counter below with 3 typos already in it (`inptu`, `[7:0)` and `clok`), so you can just press Check.

### It flags some design choices as mistakes

The model learned what is *common* in Verilog, not what is *correct*. Here is a module with nothing wrong in it, and it still flags 2 spots:

![Correct module, 2 design flags](images/check_clean.png)

- `output reg`: most outputs in the data are `wire`, so it expected `w` (92%). But `reg` is right here because `count` is assigned in an `always` block.
- The `)` that closes the port list: it expected another port (92%).

These 2 flags show up on every version below. Watch for the new ones.

### Real mistakes get flagged right away

Change one bracket, `[7:0]` to `[7:0)`, and it catches it at 100%:

![Wrong bracket flagged](images/check_bracket.png)

A `;` instead of `,` between ports (91%):

![Semicolon instead of comma flagged](images/check_semicolon.png)

A misspelled keyword, `inptu` (100%):

![inptu flagged](images/check_inptu.png)

A misspelled signal name. The clock was declared as `clk`, so `clok` gets flagged (97%):

![clok flagged](images/check_clok.png)

It doesn't catch everything. In my tests it missed a `;` changed to `:`, a missing `;`, `@[posedge` and `if (rst]`. It only looks backwards, so a mistake that still looks like a normal start of something else gets past it.

---

## Files

| File | What it is |
|---|---|
| `train.py` | Loads the data, trains the model and saves it to `verilog_mlp.pt` |
| `generate.py` | Loads the trained model and writes Verilog from a prompt you type |

The training data (`verilog.txt`) and the trained weights are not in the repo.

---

## The data

I sourced 20 MB of Verilog code from open-source projects. The file has 98 different characters, and each file (later each module) is separated by a `\0` character so the model can learn where one ends and the next begins. I kept the last 10% as a test set the model never trains on.

![Train/test split](images/data_split.png)

The first version of the data included chip-level files full of power-pin connections (`VPWR`, `VGND`, `VDD`, `VSS`). That turned out to be a problem (see "Generating code" below), so I rebuilt it to contain only `module ... endmodule` blocks, with no testbenches or power-pin hookups.

---

## How the model works

Every character is turned into a number, and every number into a **one-hot** list of 98 values (all zeros except a single 1). One-hot matters: if `a` were just the number 65 and `b` 66, the network would treat them as almost the same character. With one-hot, every character is equally different from every other.

The model reads the last 256 characters, lines up their one-hot lists into one long input of

$$256 \times 98 = 25{,}088$$

numbers, and predicts the next character:

```
25,088 inputs → 256 (ReLU) → 256 (ReLU) → 98 scores → softmax → probabilities
```

![One-hot encoding](images/one_hot.png)

Both spaces in `clk <= 1;` land on the same position (3), and `<` and `=` sit next to each other only because of where they fall in the sorted list. The network doesn't treat neighbouring positions as similar; each of the 98 positions has its own weights.

![The network](images/network.png)

Almost all of the parameters are in the first layer: $25{,}088 \times 256 \approx 6.4$ million of the 6.5 million.

![Weights per layer](images/weights_per_layer.png)

That first layer is the model's biggest weakness: every one of the 256 character positions has its own 25,088 × 256 block of weights, so a pattern learned at one position has to be learned again at every other position.

The loss is cross-entropy, $L = -\log p_{\text{correct}}$, averaged over the batch. A useful way to read it is $e^{L}$, roughly how many characters the model is "choosing between":

| Loss | $e^{L}$ | Meaning |
|---|---|---|
| 4.58 | 98 | random guessing |
| ~2.5 | ~12 | a model that only looks at the previous character |
| **~1.1** | **~3** | **this model** |

---

## Training

![One training step](images/training_step.png)

Each of the 512 examples in a step is a 256-character piece of real Verilog and the one character that really came next. The loss is the average over all 512, and one backward pass works out how every weight should change to lower it.

![Loss curve](images/loss_curve.png)

- **One example per step barely learned.** My first version trained on one 256-character chunk per step. After 10,000 steps the averaged loss was still about 3.3, worse than a model that only looks at the previous character. 10,000 steps × 1 example is only 0.05% of the data.
- **512 chunks per step fixed it.** Each step now picks 512 random spots in the file, so the model sees 512 examples at once and averages their errors. The GPU does all 512 in about the same time as one. Test loss dropped to about 2.1 within 500 steps.
- **It levelled off at about 1.1.** After about 20,000 steps, the test loss stopped improving. For the second half of training, I lowered the learning rate from 0.001 to 0.0001. The jumps of ±0.15 are mostly noise, because each test point is a single batch of 512.

(This chart is from the first version of the data.)

![Examples seen](images/examples_seen.png)

### Speed

The full run was 30,000 steps × 512 examples, about **15.4 million examples**. Each example costs roughly 6 operations per weight (forward plus backward pass):

$$6 \times 6.5\text{M} \times 512 \times 30{,}000 \approx 6 \times 10^{14}\ \text{operations}$$

![GPU vs CPU](images/gpu_vs_cpu.png)

| Setup | Examples per second | Time for 15.4 million examples |
|---|---|---|
| GPU, 512 per step (measured) | about 23,000 | **about 10–12 minutes** (roughly 20 ms per step) |
| CPU, 512 per step (estimate) | about 5,000 | roughly 25 minutes to 1.5 hours |
| GPU, 1 per step (estimate) | about 1,000 | roughly 3–6 hours |
| CPU, 1 per step (estimate) | about 250 | roughly 14–21 hours |

**Why 512 at once is so much faster.** One step on the GPU takes about the same time whether it handles 1 example or 512: the GPU's thousands of cores work on all 512 at the same time, and most of the time per step is fixed overhead (Python, launching GPU work, the optimizer update). Doing 512 per step spreads that overhead across 512 examples. With 1 per step, both the GPU and the CPU spend almost all their time on overhead, and the CPU also has to read all 6.5 million weights from memory for every single example.

**Why the GPU beats the CPU.** The work is almost all one big matrix multiply per layer: $512 \times 25{,}088$ inputs times $25{,}088 \times 256$ weights in the first layer, about 3.3 billion multiply-adds per step just for the forward pass. A GPU is built for exactly this. A CPU has a handful of cores, so the same multiply takes several times longer.

**Why it's not even faster.** At the measured speed, the GPU averaged under 1 trillion operations per second, well below what it can do:

$$\frac{6 \times 10^{14}\ \text{operations}}{\approx 660\ \text{s}} \approx 0.9 \times 10^{12}\ \text{operations/s}$$

The GPU averaged under 1 trillion operations per second, well below what it can do. The bottleneck is building each batch with a Python loop (`torch.stack` over 512 slices), which launches 512 tiny GPU operations per step. Building the batch with one indexing operation is the next speed-up to try.

---

## Generating code

To write code, the model guesses one character, adds it to the text, and guesses again. It always needs exactly 256 characters of context, so the prompt goes after the real ending of a file plus a `\0`. That looks exactly like the start of a new file in the training data.

**Starting with 256 `\0` characters didn't work.** The model had never seen more than one `\0` in a row, so it only produced invisible characters. The model behaves well only when its input looks like something from training.

**Always picking the most likely character (argmax) got stuck in a loop.** It started well and then locked onto `V`, because power-pin names like `VDD` and `VSS` were all over the first dataset:

```
`default_nettsed non

module DV   (pino_clk_out),
    .SUP_COUN(VDDR_VDD),
    .D(VVSW_V,VDDVC,
    .VDVC(VSDD),
    .SUVVDDVVVDDVVSD),
  VVSD(VVVDVVDDVVVSSVVVVVVVDVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV...
```

**Random sampling with temperature 0.7 broke the loop.** Instead of always taking the top choice, it picks characters randomly according to their probabilities:

$$p_k = \frac{e^{s_k / T}}{\sum_j e^{s_j / T}}$$

A low temperature (0.4) acts almost like argmax and brought the `VVVV` loop back. 0.7 gave varied, Verilog-flavoured text:

```
  assign mem_axc_ack_i      = {end_slatus_valid_vfl_ario_cnr_dfr_1_n
    ,
      .clk_in_addr_rest_mode_ack_data = 1'b0;

    // output reg [7:0] i_rbm_addo_out;
```

It learned real pieces of syntax (`assign`, `1'b0;`, `output reg [7:0]`, comments) and designers' naming habits (`_valid`, `_addr`, `_ack`, `_i`/`_o` suffixes), but it doesn't hold a module together.

**After switching to modules-only data**, the power-pin loops were gone and it started writing real-looking port declarations with parameterized widths:

```
module(ex_dinst (pachen_reg)
    output wire [P_WIDTH-1:0] part_dtu_tx_en,
    output wire [7:0]  state;
output  [DOR_WIDTH-1:0]   sele_state_n
```

It mixes two coding styles: ports declared inside the brackets ending in commas, and ports declared after the brackets ending in semicolons. Both styles are common in the data.

---

## Running it

```
py -m pip install torch --index-url https://download.pytorch.org/whl/cu130
py train.py
py generate.py
```

`verilog.txt` needs to be in the same folder.
