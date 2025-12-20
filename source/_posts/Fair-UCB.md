---
title: Fair-UCB — Balancing Reward and Fairness in Multi-Armed Bandits
date: 2025-12-11 17:46:30
tags: Reinforcement Learning
---

**Status:** Ongoing Research / Implementation Complete
**Key Concepts:** Reinforcement Learning, Convex Optimization, Algorithmic Fairness

---

## 1. The Multi-Armed Bandit (MAB)

In reinforcement learning, the Multi-Armed Bandit (MAB) problem is a classic dilemma. Imagine a gambler standing in front of a row of slot machines ("bandits"), each with an unknown probability of paying out a reward.

The gambler's goal is simple: maximize total winnings over a fixed number of rounds $T$. To do this, they must balance two competing forces:

- **Exploitation:** Pulling the arm believed to be the best based on current knowledge.
- **Exploration:** Trying less-tested arms to see if they might be even better.

Formally, consider a $K$-armed stochastic bandit with arm means $\mu_1, \dots, \mu_K$. At each round $t$, the learner selects an arm $A_t \in \{1,\dots,K\}$ and observes a reward $R_{t}$ = $X_{t,A_t} \in [0,1]$ with $\mathbb{E}[X_{t,i}] = \mu_i$.

The core objective is to maximize the expected cumulative reward:

$$
\max \; \mathbb{E}\left[ \sum_{t=1}^T R_{t} \right]
$$

Standard algorithms like **Upper Confidence Bound (UCB)** solve this efficiently, achieving near-optimal rewards with logarithmic regret $O(\log T)$. In other words, they learn fast which arm is best while minimizing lost reward.

Formally, UCB maintains for each arm $i$:

- an empirical mean reward $\hat{\mu}_i(t)$, which represents the average reward obtained from arm $i$ up to time $t$. This is the exploitation term and is updated after each pull.
- a confidence radius that shrinks as the arm is sampled. This represents the exploration term and is larger for arms that have been sampled fewer times, encouraging the algorithm to explore uncertain actions.

At round $t$, the agent selects:

$$
A_{t}
= \arg\max_{i \in \{1,\dots,K\}}
\left[
\hat{\mu}_i(t)
+
\sqrt{\frac{2 \log t}{N_i(t)}}
\right],
$$

where $N_i(t)$ is the number of times arm $i$ has been pulled before round $t$.

---

## 2. Evaluating Bandit Algorithms: Reward and Regret

Before going through the rest of the blog, we first need to understand a way to evaluate a learning algorithm for the multi-armed bandit problem.

Since rewards are stochastic and the learner does not know the true arm means in advance, performance cannot be judged by a single trajectory. Instead, we compare the learner against an idealized benchmark.

### 2.1 The Oracle Benchmark

Let's assume that there is an oracle, that knows the best possible arm at every step. How ? That's why it is Oracle.

Let

$$
i^\star
=
\arg\max_{i \in \{1,\dots,K\}} \mu_i
$$

denote the optimal arm with the highest expected reward.

An oracle that knows the true means would pull arm $i^\star$ at every round, achieving an expected cumulative reward of:

$$
T \cdot \mu_{i^\star}
$$

This oracle is unattainable in practice but serves as a natural gold standard for us to evaluate our approximate learning algorithms.

---

### 2.2 Regret: Ideal Reward vs. What We Obtain

Once we have defined the oracle benchmark, or know the ideal path, we need a way to compute the loss incurred by a learning algorithm that does not have access to this information. The performance of a learning algorithm is measured via **regret**, which captures how much reward is lost by not always pulling the optimal arm.

First, we define the _suboptimality gap_ for each arm:

$$
\Delta_i = \mu_{i^\star} - \mu_i,
$$

where $\mu_i$ is the expected reward of arm $i$, and $\mu_{i^\star}$ is the expected reward of the optimal arm chosen by the oracle.

Formally, the expected cumulative regret after $T$ rounds is:

$$
\mathcal{R}(T)
=
T \mu_{i^\star}
-
\mathbb{E}\!\left[
\sum_{t=1}^T R_t
\right].
$$

Equivalently, regret can be expressed as:

$$
\mathcal{R}(T)
=
\sum_{i=1}^K
\Delta_i \,
\mathbb{E}[N_i(T)],
\quad
\text{where }
\Delta_i
=
\mu_{i^\star}
-
\mu_i.
$$

Please refer to this [decomposition](https://www.zhuohua.me/notes/20211208101747-bandit_algorithms/?utm_source=chatgpt.com#regret-definition-and-regret-decomposition) for more details of this equivalence.

It is clear from this decomposition that regret grows as more suboptimal arms are pulled. Thus, it serves as a natural guide for a learning algorithm, acting both as a benchmark and as a loss function that should be minimized.

Algorithms try to minimize this regrest to reach the near optimal performance. For example, UCB algorithm has logarithmic regret,

$$
\mathcal{R}(T)
=
O(\log T),
$$

which is near-optimal and implies that the learner quickly identifies the best arm and spends most of the horizon exploiting it.

---

## 3. Where UCB Fails: The Winner-Takes-All Effect

While standard UCB is mathematically optimal, it can be ruthlessly "greedy." Once it identifies a slightly superior arm, it may abandon all others. In practice, this can lead to serious fairness issues:

**Practical Implications of Unfairness:**

- **Content Recommendation:** Maximizing clicks quickly favors viral creators, leaving new or niche creators with zero exposure ("starvation"), reducing platform diversity.
- **Resource Allocation:** In cloud computing, focusing only on the fastest servers can overload them while leaving others idle, risking system crashes.

It happens because algorithm and regret is agnostic to the distribution of actions across arms as its sole purpose is to maximize the reward. But we want to change the problem and account for exposure quota as well thus ensuring fairness. Now this concept of fairness is debatable and limited indeed. But while enforcing our concept of fairness, we still want algorithm to achieve optimal regre. This observation motivates the central question of this work:

> **Can we retain strong regret guarantees while enforcing explicit exposure constraints?**

**The Constraint:**

We don't just want to maximize reward, we want to ensure fairness, defined as a minimum exposure guarantee. We will define a minimum quota $q_{i}$ $\in$ $[0, 1]$ for each arm $i$, that represents the fraction of total timesteps T. The constraint dictates that each arm $i$ must be pulled at least $q_{i}$ of the total $T$ times.

It can be defined as follows:

$$
\begin{aligned}
& N_{i}(T) \ge q_{i}
& \text{such that} && \sum q_i \leq 1
\end{aligned}
$$

Where $N_{i}(T)$ is the number of times arm $i$ is pulled. This ensures no arm is starved.

More formally, this problem can be written as following:

$$
\begin{aligned}
& \max_{\pi} && \mathbb{E}\Bigg[\sum_{t=1}^T R_t \Bigg] \\
& \text{subject to} && N_i(T) \ge q_i \, T, \quad \forall i \in \{1, \dots, K\}.
\end{aligned}
$$

> **Note:** In this formulation, the quotas $q_{i}$ are fixed and known in advance, and rewards are assumed to be bounded and independent.

---

## 4. Fair-UCB: A Primal-Dual Perspective

To enforce fairness while still maximizing reward, we need a strategy that **dynamically adapts** as the algorithm learns. Instead of using static penalties, we treat fairness constraints as part of a **game between two players**: the learner and a regulator. This leads us naturally to a **Lagrangian saddle-point formulation**.

---

#### 4.1 Lagrangian Formulation

Think of this as a **two-player game**:

- **Primal Player (Learner):** Wants to pick arms to maximize reward, just like a gambler choosing slot machines.
- **Dual Player (Regulator):** Monitors which arms are being starved, and assigns a “price” or penalty to encourage exploration of under-served arms.

We encode this formally with non-negative dual variables $\boldsymbol{\nu} = (\nu_1, \dots, \nu_K)$ representing the **current “penalty” for under-served arms**. The Lagrangian is:

$$
\mathcal{L}(\pi, \boldsymbol{\nu}) = \sum_{t=1}^T \mathbb{E}_{\pi}[\mu_{A_t}] + \sum_{i=1}^K \nu_i \big( N_i(T) - q_i T \big)
$$

- **First term:** Cumulative reward of the learner.
- **Second term:** Penalty for violating the exposure quota $q_i$.

The goal is a **saddle-point problem**:

$$
\max_\pi \min_{\boldsymbol{\nu} \ge 0} \mathcal{L}(\pi, \boldsymbol{\nu})
$$

> **Intuition**: The learner chooses a strategy $\pi$ to maximize reward **while accounting for penalties**, and the regulator adjusts $\nu_i$ to minimize violations.

---

#### 4.2 Primal Update: Fairness-Aware Arm Selection

At each round $t$, the learner selects an arm using an **augmented UCB index**:

$$
A_t = \arg\max_i \Big( \hat{\mu}_i(t) + \sqrt{\frac{2 \ln t}{N_i(t)}} + \nu_i(t) \Big)
$$

- **First two terms:** Standard UCB — exploitation (empirical mean $\hat{\mu}_i(t)$) + exploration (uncertainty bonus).
- **Third term ($\nu_i(t)$):** Dynamic subsidy from the regulator. If an arm is under-exposed, this term grows and increases the probability of selecting that arm.

> **Intuition:** The learner is still trying to maximize reward, but now it “listens” to the regulator, making sure neglected arms aren’t starved.

---

#### 4.3 Dual Update: Enforcing Exposure Quotas

After each action, the dual player updates the “penalty” for each arm:

$$
\nu_i(t+1) = \big[ \nu_i(t) + \eta_t (q_i - \mathbb{I}\{A_t = i\}) \big]_+, \quad \eta_t = \eta_0 / \sqrt{t}
$$

- **If $A_t \neq i$:** The arm wasn’t chosen, so the subgradient $(q_i - 0 = q_i)$ is positive → increase $\nu_i(t)$.
- **If $A_t = i$:** The arm was chosen, so $(q_i - 1 < 0)$ → decrease $\nu_i(t)$.

This **feedback loop** dynamically balances fairness and reward:

- Under-served arms get higher priority.
- Over-served arms are gradually penalized less.

---

### 4.4 Regret Guarantees Under Fairness Constraints

The beauty of the Online Primal-Dual approach is that it provides provable guarantees for how well the algorithm learns, even while respecting quotas. Let’s unpack what happens and why.

For our purposes, the main metric of interest is **cumulative regret**, which measures how much reward we lose compared to always picking the optimal arm. Formally, after $T$ rounds:

$$
R_T = \sum_{t=1}^T (\mu^* - \mu_{A_t})
$$

where $\mu^* = \max_i \mu_i$ is the best possible mean reward.

The Online Primal-Dual UCB algorithm achieves:

$$
\mathbb{E}[R_T] = O(\log T + \sqrt{T})
$$

$\log T$ term is the standard cost of exploration inherent in UCB. While the $\sqrt{T}$ arises from dynamically enforcing exposure quotas.

The important takeaway is that the algorithm **balances reward and fairness automatically**, without the need for hand-tuned constants. The $\sqrt{T}$ term is unavoidable if we want guarantees, but it grows sublinearly, so the average regret per round vanishes as $T$ increases.

To understand the bound more intuitively, we can conceptually split regret into two components similar to how the fair ucb algorithm is split into primal and dual parts. The first is the **primal error**, which comes from the usual UCB exploration. If we ignored fairness, this alone would give the classical $O(\log T)$ regret. The second component is the **dual error**, which comes from dynamically adjusting the "penalties" $\nu_i(t)$ for under-served arms. These penalties push the algorithm to select arms it might otherwise avoid. As we use a decaying step size during the dual variable updates, online convex optimization theory[^1] guarantees that the additional regret from enforcing fairness is bounded by $O(\sqrt{T})$ in worst case scenario.

So, the total regret can be written roughly as:

$$
R_T \le R_{\text{primal}} + R_{\text{dual}} = O(\log T + \sqrt{T})
$$

In other words, the primal-dual mechanism ensures that the algorithm simultaneously learns which arms are best while dynamically correcting for under-exposure, achieving a **sublinear regret** that vanishes on average over time.

---

## 5. Preliminary Results & Theoretical Guarantees

The main challenge was ensuring fairness doesn't destroy learning. We decompose the regret (the cost of learning) into two parts:

- **Statistical Cost:** Standard UCB cost of identifying the best arm.
- **Fairness Cost:** Extra cost from forcing sub-optimal arms to meet quotas.

**Result:** Fair-UCB achieves a regret bound of $O(\sqrt{T})$. While higher than unconstrained UCB ($O(\log T)$), this is the price for guaranteeing fairness. Importantly, **constraint violation** (how much we miss quotas) decreases to zero over time.

> **Comparison to other approaches:** Methods like Fair Thompson Sampling or ε-greedy with fairness constraints exist, but Fair-UCB's Primal-Dual approach provides strong theoretical guarantees and a natural way to balance reward and fairness.

---

## 6. Experimental Results

To validate the approach, I ran experiments on a 5-arm Bernoulli bandit with reward probabilities [0.1, 0.3, 0.2, 0.2, 0.2] over a horizon of T=10,000 (seed 42). Fairness quotas were set uniformly to 0.2 for each arm (i.e., each arm should get exactly 20% exposure in expectation). The dual step size was η₀=0.1

The key metric here is **cumulative regret normalized by $\sqrt T$**, which helps visualize the regret growth rate:

- If the curve plateaus, regret is $O(\log T)$ or better.
- If it grows linearly, regret is $O(\sqrt T)$.

![Cumulative Regret over √T for UCB, FairUCB, and Primal-Dual UCB](/Vision-Diaries/images/cumulative_regret_over_sqrt_t.svg)

<!-- Alt text for accessibility and SEO -->

**Figure 1:** Cumulative regret divided by $\sqrt t$ vs. time steps t. Standard UCB (blue) quickly identifies the best arm (mean 0.3) and achieves near-constant normalized regret, consistent with O(log T) total regret. Primal-Dual UCB (green) enforce the 20% exposure quotas, forcing continued pulls of suboptimal arms, leading to linearly growing normalized regret, an empirical evidence of the $O(\sqrt T)$ fairness cost discussed in Section 4.4.

To make this behavior more explicit, we additionally visualize the **empirical pull fractions** of each arm over time.

![Arm 1 Pull Fraction](/Vision-Diaries/images/pull_fraction_arm_1.svg)
**Figure 2(a):** Empirical pull fraction for Arm 1 (mean 0.1). Under Primal-Dual UCB, exposure converges to the target quota of 0.2, whereas Standard UCB rapidly suppresses pulls of this suboptimal arm.

![Arm 2 Pull Fraction](/Vision-Diaries/images/pull_fraction_arm_2.svg)
**Figure 2(b):** Empirical pull fraction for Arm 2 (mean 0.3, optimal arm). Standard UCB concentrates almost all probability mass on this arm and assigns 69.3% of pulls to this arm, while Primal-Dual UCB limits its exposure to satisfy the fairness constraint.

![Arm 3 Pull Fraction](/Vision-Diaries/images/pull_fraction_arm_3.svg)
**Figure 2(c):** Empirical pull fraction for Arm 3 (mean 0.2). Primal-Dual UCB maintains the prescribed exposure, while Standard UCB gradually reduces pulls in favor of the optimal arm.

![Arm 4 Pull Fraction](/Vision-Diaries/images/pull_fraction_arm_4.svg)
**Figure 2(d):** Empirical pull fraction for Arm 4 (mean 0.2). Exposure under Primal-Dual UCB converges to the quota, whereas Standard UCB violates the constraint.

![Arm 5 Pull Fraction](/Vision-Diaries/images/pull_fraction_arm_5.svg)
**Figure 2(e):** Empirical pull fraction for Arm 5 (mean 0.2). Similar behavior is observed, confirming consistent satisfaction of exposure constraints.

Together, Figures 2(a–e) explain the regret trends observed in Figure 1. Standard UCB minimizes regret by aggressively exploiting the optimal arm, while Primal-Dual UCB deliberately allocates pulls to suboptimal arms to satisfy fairness constraints. This forced exploration accounts for the additional $O(\sqrt T)$ regret term, while remaining sublinear overall.

These results confirm that:

- Standard UCB is highly efficient when fairness is ignored.
- The primal-dual mechanism successfully trades off reward for provable fairness without catastrophic regret (still sublinear).

This matches the theoretical bound: the extra $O(\sqrt T)$ term is the unavoidable price for hard exposure guarantees.

> **Reproducibility and Further Experiments.**  
> All experiments and figures in this section are fully reproducible.  
> To explore alternative reward distributions, fairness quotas, horizons, or algorithms, readers can clone the repository and run the provided experiment scripts:
>
> **Repository:** https://github.com/umair-hassan2/fair-ucb
>
> The code is modular and allows easy extension for additional bandit settings and fairness constraints.

---

## References

[^1]: Zinkevich, M. (2003). _Online Convex Programming and Generalized Infinitesimal Gradient Ascent_. ICML.
