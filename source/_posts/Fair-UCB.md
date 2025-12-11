---
title: Fair-UCB — Balancing Reward and Fairness in Multi-Armed Bandits
date: 2025-12-11 17:46:30
tags: Reinforcement Learning
---

**Status:** Ongoing Research / Implementation Complete
**Key Concepts:** Reinforcement Learning, Convex Optimization, Algorithmic Fairness

---

## 1. The Context: The Multi-Armed Bandit (MAB)

In reinforcement learning, the Multi-Armed Bandit (MAB) problem is a classic dilemma. Imagine a gambler standing in front of a row of slot machines ("bandits"), each with an unknown probability of paying out a reward.

The gambler's goal is simple: maximize total winnings over a fixed number of rounds $T$. To do this, they must balance two competing forces:

- **Exploitation:** Pulling the arm believed to be the best based on current knowledge.
- **Exploration:** Trying less-tested arms to see if they might be even better.

Standard algorithms like **Upper Confidence Bound (UCB)** solve this efficiently, achieving near-optimal rewards with logarithmic regret $O(\log T)$. In other words, they learn fast which arm is best while minimizing lost reward.

---

## 2. The Problem: The "Winner-Takes-All" Bias

While standard UCB is mathematically optimal, it can be ruthlessly "greedy." Once it identifies a slightly superior arm, it may abandon all others. In practice, this can lead to serious fairness issues:

**Practical Implications of Unfairness:**

- **Content Recommendation:** Maximizing clicks quickly favors viral creators, leaving new or niche creators with zero exposure ("starvation"), reducing platform diversity.
- **Resource Allocation:** In cloud computing, focusing only on the fastest servers can overload them while leaving others idle, risking system crashes.

**The Constraint:**

We don't just want to maximize reward; we want to ensure fairness, defined as a minimum exposure guarantee. Each arm $i$ must be pulled at least a certain percentage of the time $r_{i}$:

$$
N_{i}(T) \ge r_{i} \cdot T
$$

Where $N_{i}(T)$ is the number of times arm $i$ is pulled. This ensures no arm is starved.

> **Note:** In this formulation, the quotas $r_{i}$ are fixed and known in advance, and rewards are assumed to be bounded and independent.

---

## 3. The Solution: Fair-UCB (Online Primal-Dual Approach)

How can we maintain high rewards while strictly enforcing these quotas? Simple heuristics like round-robin guarantee fairness but hurt performance.

**Fair-UCB** uses an **Online Primal-Dual (Lagrangian) framework**, treating the problem as a game between two players learning simultaneously:

- **Primal Player (The Bandit):** Aims to maximize reward, selecting arms based on their estimated quality plus a "fairness bonus."
- **Dual Player (The Regulator):** Monitors quotas. If an arm is underused (below its quota $r_{i}$), it increases a "price" for that arm, encouraging the Primal Player to pick it.

**Algorithm Mechanics:**

The agent selects the arm that maximizes:

$$
A_{t} = \text{UCB Index} + \nu_{i}(t)
$$

Here, $\nu_{i}(t)$ is a dynamic variable that grows when an arm is neglected and shrinks when an arm is over-played. This forces exploration not just for learning but to satisfy fairness quotas.

_Intuition:_ The Dual Player acts like a regulator nudging the system, while the Primal Player continues learning to maximize reward.

---

## 4. Preliminary Results & Theoretical Guarantees

The main challenge was ensuring fairness doesn't destroy learning. We decompose the regret (the cost of learning) into two parts:

- **Statistical Cost:** Standard UCB cost of identifying the best arm.
- **Fairness Cost:** Extra cost from forcing sub-optimal arms to meet quotas.

**Result:** Fair-UCB achieves a regret bound of $O(\sqrt{T})$. While higher than unconstrained UCB ($O(\log T)$), this is the price for guaranteeing fairness. Importantly, **constraint violation** (how much we miss quotas) decreases to zero over time.

> **Comparison to other approaches:** Methods like Fair Thompson Sampling or ε-greedy with fairness constraints exist, but Fair-UCB's Primal-Dual approach provides strong theoretical guarantees and a natural way to balance reward and fairness.

---

## Coming Soon: Full Implementation & Proofs

In the next update, I will share:

- Detailed derivation of the $O(\sqrt{T})$ bound
- Python implementation of the Primal-Dual updates
- Graphs comparing Fair-UCB with Standard UCB
- Examples of practical applications in content recommendation and resource allocation
