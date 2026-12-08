"""Port of the released IECO MATLAB update rules, not the differing paper equations.

Tang et al. (2025), DOI 10.1186/s40537-025-01260-0.
Reference: junbolian/IECO commit 2956f2b523a09b1b7eab2a847492e5956999d6ef.
NumPy PCG64 random streams differ from MATLAB. P*E is evaluated algebraically
as pi*i/M to avoid division by zero; mathematically identical for nonzero P.
"""
import math
import numpy as np


def schedules(i, total, n, rng):
    t = 1/(1+math.exp(-2*(i/total-0.5)))
    return {'g1': int(math.floor(n*(0.4-0.2*math.exp(-5*i/total))+0.5)),
            'g2': int(math.floor(n*(0.1+0.1*math.exp(-5*i/total))+0.5)),
            'jump': 0.1*math.exp(-10*(i-1)/total),
            'r1': float(rng.random()), 'r2': float(rng.random()),
            'p': float(4*rng.normal()*(1-t)), 'pe': math.pi*i/total,
            'w': float(rng.normal()*math.log(2-t))}


def levy(dim, rng):
    beta = 1.5
    sigma = (math.gamma(1+beta)*math.sin(math.pi*beta/2)/
             (math.gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    return rng.normal(size=dim)*sigma / np.maximum(np.abs(rng.normal(size=dim)), 1e-300)**(1/beta)


def proposal(x, j, best, i, total, s, rng):
    current = x[j]
    stage = i % 3
    count = s['g1'] if stage == 1 else s['g2']
    if j < count:
        if stage == 1:
            y = current+s['w']*(current.mean()-current)*levy(x.shape[1], rng)
        elif stage == 2:
            y = current+(best-x.mean(axis=0))*math.exp(i/total-1)*levy(x.shape[1], rng)
        else:
            y = current+(best-current)*rng.normal()-(best-current)*rng.normal()
    else:
        schools = x[:max(1, count)]
        close = schools[np.abs(schools-current).sum(axis=1).argmin()]
        jump = math.floor(rng.random()/s['jump'])*s['jump']
        if stage == 1:
            y = current+s['w']*(close-current)*jump
        elif stage == 2:
            factor = s['pe'] if s['r1'] < .5 else s['p']
            y = current-(s['w']*close-(factor*s['w']*close-s['p']*current))*jump
        else:
            factor = s['pe'] if s['r2'] < .5 else s['p']
            y = best-(factor*best-s['p']*current)*jump
    return np.clip(y, 0, 1)


def run(objective, dim, population=12, iterations=18, seed=0, state=None, checkpoint=None):
    if population < 4 or iterations < 3:
        raise ValueError('IECO requires population >= 4 and iterations >= 3')
    rng = np.random.default_rng(seed)
    lengths = [2*iterations//3, iterations-2*iterations//3]
    if state is None:
        state = {'phase': 0, 'completed_iteration': 0, 'x': None,
                 'evaluations': 0, 'overall_score': None, 'overall_position': None, 'history': []}
    else:
        rng.bit_generator.state = state['rng']

    def save():
        state['rng'] = rng.bit_generator.state
        if checkpoint:
            checkpoint(state)

    while state['phase'] < 2:
        phase = state['phase']
        if state['x'] is None:
            u = rng.random((population, dim))
            x = 4*u*(1-u)  # Released initializer uses a fresh uniform draw for each coordinate.
            fitness = np.array([objective(z) for z in x])
            if not np.isfinite(fitness).all():
                raise ValueError('Objective must return finite scalar fitness')
            state['evaluations'] += population
            order = np.argsort(fitness, kind='stable')
            x, fitness = x[order], fitness[order]
            state.update(x=x.tolist(), fitness=fitness.tolist(), phase_score=float(fitness[0]),
                         phase_position=x[0].tolist(), completed_iteration=0)
            if state['overall_score'] is None or fitness[0] <= state['overall_score']:
                state.update(overall_score=float(fitness[0]), overall_position=x[0].tolist())
            save()
        x = np.array(state['x']); fitness = np.array(state['fitness'])
        best = np.array(state['phase_position']); best_score = state['phase_score']
        for i in range(state['completed_iteration']+1, lengths[phase]+1):
            s = schedules(i, iterations, population, rng)
            new_x, new_f = x.copy(), fitness.copy()
            for j in range(population):
                y = proposal(x, j, best, i, iterations, s, rng)
                value = float(objective(y))
                state['evaluations'] += 1
                if not math.isfinite(value):
                    raise ValueError('Objective must return finite scalar fitness')
                if value <= fitness[j]:
                    new_x[j], new_f[j] = y, value
                if value < best_score:
                    best_score, best = value, y.copy()
            order = np.argsort(new_f, kind='stable')
            x, fitness = new_x[order], new_f[order]
            if best_score <= state['overall_score']:
                state.update(overall_score=best_score, overall_position=best.tolist())
            state.update(x=x.tolist(), fitness=fitness.tolist(), phase_score=best_score,
                         phase_position=best.tolist(), completed_iteration=i)
            state['history'].append({'phase': phase+1, 'iteration': i,
                                     'evaluations': state['evaluations'], 'best': state['overall_score']})
            save()
        state.update(phase=phase+1, x=None, completed_iteration=0)
        save()
    return state
