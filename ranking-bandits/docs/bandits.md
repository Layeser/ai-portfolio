# Bandits for ranking, explained

> How can a website learn which products to show at the top of a page, when nobody knows in advance what users will
> click, and every badly chosen list costs real clicks? This page explains the idea behind the code of this project,
> for readers who have never met reinforcement learning.

## 1. The problem in one example

An online shop has 100 products and room for 5 at the top of its home page. Each product has a true probability of
being clicked when a user sees it, but **nobody knows these probabilities**. The shop must still show a list to every
visitor, right now, and improve the list as clicks come in.

Two naive strategies fail:

- **Always show the current best guess.** After a few visitors, the shop sticks to whatever looked good early. A
  product that was never shown, or unlucky at first, is never given a second chance, even if it is the best one.
- **Show random products to measure them all.** The estimates become accurate, but thousands of visitors see a poor
  list in the meantime.

The right answer lies between the two, and finding it is the subject of **bandit algorithms**.

## 2. Where this sits in machine learning

**Supervised learning** learns from a fixed dataset where the right answer is given ("this photo is a cat").
**Reinforcement learning (RL)** learns by acting: an *agent* chooses an *action*, the *environment* answers with a
*reward*, and the agent adjusts its choices to collect as much reward as possible over time. Nobody tells it which
action was right; it only sees the consequence of the action it took.

```mermaid
flowchart LR
    A["agent (policy)<br/>chooses 5 products"] -->|"action: a ranked list"| E["environment<br/>a visitor"]
    E -->|"reward: click"| C["Click"]
    E -->|"reward: no click"| N["No click<br/>(five failures)"]
    C --> A
    N --> A
    style N fill:#fff3cd,stroke:#b58105,stroke-width:2px
```

A **multi-armed bandit** is the simplest RL problem. The name comes from slot machines ("one-armed bandits"): facing
several machines with unknown payouts, which arm do you pull? It is RL without a *state*: the choice of today does not
change the situation of tomorrow (showing a product does not change the next visitor). That makes bandits much simpler
than full RL (games, robots), and very widely used for online decisions: recommendation, ads, A/B tests that adapt
while they run.

Here, each product is an "arm", and the agent pulls five at a time, in order.

## 3. Exploration, exploitation, and regret

Every policy must balance two needs:

- **Exploit**: show the products that look best so far, to get clicks now.
- **Explore**: show products whose value is still uncertain, to learn and get more clicks later.

The cost of not knowing is measured by the **regret**: after $T$ visitors, the clicks the shop *would* have obtained by
always showing the true best five products, minus the clicks it actually obtained.

```math
R(T) = \sum_{t=1}^{T} \Big( P(\text{click} \mid \text{best list}) - P(\text{click} \mid \text{list shown at } t) \Big)
```

A good policy has a regret that grows more and more slowly: it stops making mistakes once it has learned. Random
ranking keeps making them, so its regret grows in a straight line. The project uses the true probabilities to compute
this expected regret ([`environment.py`](../src/rankbandit/environment.py)), which gives smooth curves that can be
compared across policies.

## 4. The cascade model: how users read a list

Users do not look at the five products at once. The project assumes the **cascade model**: a user scans the list from
the top and clicks the **first** product that attracts them, then leaves. With $p_i$ the attraction probability of
product $i$, a list $(a_1, \dots, a_5)$ gets a click with probability

```math
P(\text{click}) = 1 - \prod_{k=1}^{5} \big(1 - p_{a_k}\big)
```

The feedback is **partial**, and reading it correctly is the key to the whole project:

| position | what we learn |
|---|---|
| above the click | seen and **not** clicked: one failure each |
| the clicked one | seen and clicked: one success |
| below the click | **never seen**: no information at all |
| no click | all five were seen and none clicked: five failures |

Counting "not clicked" as "not attractive" for the products below the click would wrongly punish them. The update
shared by every policy, in [`policies.py`](../src/rankbandit/policies.py), counts only what was seen:

```python
last_seen = click if click is not None else len(ranking) - 1
seen = ranking[: last_seen + 1]
self.trials[seen] += 1
if click is not None:
    self.successes[ranking[click]] += 1
```

Each product thus keeps two counters, `trials` (times seen) and `successes` (clicks). Their ratio is its estimated
click rate. The policies differ only in **how they turn these counters into a score** to rank products.

## 5. The policies, from simplest to best

| policy | idea in one line |
|---|---|
| Random | ignore the data: a baseline |
| ε-greedy | exploit the best estimates, explore at random 5 % of the time |
| UCB | be optimistic: rank by the best click rate still plausible |
| KL-UCB | the same idea, with a plausibility range fitted to clicks (yes / no) |
| Thompson sampling | rank by a random draw from what we believe each click rate could be |
| Discounted Thompson | Thompson sampling that slowly forgets old clicks |

**ε-greedy.** Most of the time, rank by the estimated click rate; with probability ε = 0.05, rank at random. Simple,
but its exploration is blind: it wastes visits on products already known to be bad, and keeps doing so forever.

```python
if self.rng.random() < self.epsilon:
    return self.rng.random(self.n_items)
return np.where(self.trials == 0, np.inf, self.means)  # try every item once first
```

**UCB (Upper Confidence Bound).** "Optimism in the face of uncertainty": add to each estimate a bonus that is large
when the product has been seen rarely and shrinks as evidence accumulates. A rarely shown product gets a chance
because it *might* be good; a product shown often is judged on its record.

```python
bonus = np.sqrt(1.5 * np.log(self.t + 1) / np.maximum(self.trials, 1))
return np.where(self.trials == 0, np.inf, np.minimum(self.means + bonus, 1.0))
```

**KL-UCB.** The UCB bonus is designed for the worst case and is too generous for small click rates (1 to 5 % here).
KL-UCB computes, for each product, the highest click rate still compatible with its observed clicks, using the
Kullback–Leibler divergence suited to yes / no outcomes. The code finds it by bisection.

**Thompson sampling.** Keep, for each product, a probability distribution over its possible click rates (a Beta
distribution built from its successes and failures). At each visit, draw one plausible click rate per product and rank
by these draws. A product with few observations has a wide distribution, so it sometimes draws a high value and gets
explored; a well-known product draws values close to its true rate. Exploration fades naturally as the distributions
narrow.

```python
return self.rng.beta(1 + self.successes, 1 + self.trials - self.successes)
```

**Discounted Thompson sampling.** Multiply all counters by γ = 0.999 before each update, so old evidence weighs less.
The goal: adapt when tastes change.

## 6. What the measurements say

20,000 simulated visitors, 100 products, 10 runs per policy (details and figures in the [README](../README.md)):

| policy | lost clicks (regret) | click rate after learning, % of the best possible |
|---|---|---|
| Random | 8,948 | 33 % |
| ε-greedy | 945 | 95 % |
| UCB | 3,396 | 88 % |
| KL-UCB | 984 | 98 % |
| **Thompson sampling** | **718** | **99 %** |
| Discounted Thompson | 3,563 | 75 % |

<p align="center"><img src="../reports/figures/regret_stationary.png" width="70%" alt="Cumulative regret of each policy"></p>

Three lessons:

- **Thompson sampling wins**, and it is also the simplest to run: two counters and one random draw per product.
- **The shape of the uncertainty matters**: KL-UCB, fitted to click data, loses 3.5 times fewer clicks than UCB.
- **Forgetting did not pay off here.** When 30 % of products swap popularity, plain Thompson sampling re-adapts on its
  own, while discounting throws away evidence faster than the sparse clicks replace it. This negative result is kept
  in the benchmark on purpose.

## 7. In production, and limits

The API ([`api.py`](../src/rankbandit/api.py)) runs the same loop on real requests: `GET /ranking` returns five
products, `POST /feedback` reports the click position (or none), and the policy updates its counters. Each feedback
must refer to a ranking actually served, so a replayed or forged callback cannot distort the learning.

What this approach does not cover, by design: one ranking for every user (no personalisation; that needs *contextual*
bandits, which use user features), users who do not read top-down (grids, carousels), and products whose appeal
changes faster than clicks arrive. The [README](../README.md#limitations) lists them with the simulation's own limits.

## Glossary

| term | meaning here |
|---|---|
| arm | a product that can be shown |
| policy | the rule that picks the five products to show |
| reward | a click |
| regret | clicks lost compared with always showing the true best five |
| exploration / exploitation | showing uncertain products to learn / showing the best known ones to earn |
| posterior (Thompson) | the distribution of plausible click rates for a product, given its clicks so far |
