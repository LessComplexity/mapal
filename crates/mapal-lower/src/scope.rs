//! The scope stack and binding discipline (DESIGN §3). A scope stack maps
//! `name → payload`; the payload is generic so the effects pass (Pass B) can
//! track names only while the typing/emission passes track full
//! `Binding { obj, ty, mutable, kind }`.
//!
//! Resolution searches innermost scope first (LD1). Variables shadow functions
//! (the function/`print` fallback lives in the caller, not here). Poisoning
//! (LD9/L1107) marks a carried name unreadable after its loop.

use std::collections::BTreeMap;

/// A lexical scope: name → payload, plus per-scope poison marks.
#[derive(Clone)]
struct Scope<T> {
    bindings: BTreeMap<String, T>,
    /// Names poisoned in *this* scope (read → L1107). Poisoning a name does not
    /// remove its binding (the object still exists); it forbids reads.
    poisoned: BTreeMap<String, ()>,
    /// Whether this frame is a loop body (pushed by [`ScopeStack::push_loop`]):
    /// a routing-guard exit binding lands in the frame below it.
    loop_frame: bool,
}

impl<T> Scope<T> {
    fn new() -> Self {
        Scope {
            bindings: BTreeMap::new(),
            poisoned: BTreeMap::new(),
            loop_frame: false,
        }
    }
}

/// A stack of lexical scopes (DESIGN §3). The bottom is the function-body root.
#[derive(Clone)]
pub struct ScopeStack<T> {
    scopes: Vec<Scope<T>>,
}

impl<T: Clone> Default for ScopeStack<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> ScopeStack<T> {
    /// A stack with a single root scope.
    pub fn new() -> Self {
        ScopeStack {
            scopes: vec![Scope::new()],
        }
    }

    /// Push a fresh child scope.
    pub fn push(&mut self) {
        self.scopes.push(Scope::new());
    }

    /// Push a fresh child scope that is a loop body (see [`Self::bind_loop_exit`]).
    pub fn push_loop(&mut self) {
        let mut sc = Scope::new();
        sc.loop_frame = true;
        self.scopes.push(sc);
    }

    /// Bind `name` into the scope enclosing the innermost loop frame — where a
    /// routing guard's exit arm binds its exit value (DESIGN §8.5), however
    /// many arm frames sit above the loop body. Without a loop frame, binds
    /// into the innermost scope.
    pub fn bind_loop_exit(&mut self, name: &str, payload: T) {
        let idx = match self.scopes.iter().rposition(|s| s.loop_frame) {
            Some(i) => i.saturating_sub(1),
            None => self.scopes.len() - 1,
        };
        self.scopes[idx].bindings.insert(name.to_string(), payload);
    }

    /// Pop the innermost scope.
    pub fn pop(&mut self) {
        self.scopes.pop();
    }

    /// Bind `name` to `payload` in the innermost scope (shadowing any outer
    /// binding of the same name).
    pub fn bind(&mut self, name: &str, payload: T) {
        self.scopes
            .last_mut()
            .expect("non-empty scope stack")
            .bindings
            .insert(name.to_string(), payload);
    }

    /// Bind `name` into the scope just *below* the innermost one (the enclosing
    /// scope). Used for routing-guard exit-arm bindings, which the design places
    /// in the loop's enclosing scope, not the loop-body frame (DESIGN §8.5). If
    /// there is only one scope, binds into it.
    pub fn bind_enclosing(&mut self, name: &str, payload: T) {
        let idx = self.scopes.len().saturating_sub(2);
        self.scopes[idx].bindings.insert(name.to_string(), payload);
    }

    /// Resolve `name`, searching innermost scope first. Returns the payload and
    /// whether the binding is poisoned (reads of poisoned names → L1107).
    pub fn resolve(&self, name: &str) -> Option<(&T, bool)> {
        for scope in self.scopes.iter().rev() {
            if let Some(p) = scope.bindings.get(name) {
                let poisoned = scope.poisoned.contains_key(name);
                return Some((p, poisoned));
            }
        }
        None
    }

    /// The names bound in the innermost scope.
    pub fn innermost_names(&self) -> Vec<String> {
        self.scopes
            .last()
            .map(|s| s.bindings.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Whether `name` resolves to a binding (poisoned or not) in any scope.
    pub fn contains(&self, name: &str) -> bool {
        self.scopes.iter().any(|s| s.bindings.contains_key(name))
    }

    /// Find the scope index (innermost-first) and rebind `name` to a new
    /// payload **in the scope that already holds it** (the one-definition-rule
    /// fresh-object rebind: the symbol rebinds where it lives, DESIGN §3).
    /// Returns `false` if the name is not bound anywhere.
    pub fn rebind_existing(&mut self, name: &str, payload: T) -> bool {
        for scope in self.scopes.iter_mut().rev() {
            if scope.bindings.contains_key(name) {
                scope.bindings.insert(name.to_string(), payload);
                // A write gives the name a value again (drift-map D8.5).
                scope.poisoned.remove(name);
                return true;
            }
        }
        false
    }

    /// Poison `name` in whichever scope holds it (LD9): subsequent reads are
    /// L1107. No-op if unbound.
    pub fn poison(&mut self, name: &str) {
        for scope in self.scopes.iter_mut().rev() {
            if scope.bindings.contains_key(name) {
                scope.poisoned.insert(name.to_string(), ());
                return;
            }
        }
    }

    /// A snapshot of the whole stack (DESIGN §3 routing-guard snapshot). Cloning
    /// the stack gives each arm an independent binding view; arm-local rebinds
    /// do not escape.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// The poison marks `self` holds in the frames it shares with `base` that
    /// `base` does not: what a guard arm lowered from `base` poisoned (LD9: a
    /// loop in the arm carrying an enclosing `mut`) in the scopes around it,
    /// each as `(frame, name)` for [`Self::poison_at`].
    pub fn poisoned_since(&self, base: &Self) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        for (i, (now, was)) in self.scopes.iter().zip(&base.scopes).enumerate() {
            for name in now.poisoned.keys() {
                if !was.poisoned.contains_key(name) {
                    out.push((i, name.clone()));
                }
            }
        }
        out
    }

    /// The bindings `self` holds, in the frames it shares with `base`, under
    /// names `base` holds there too, that are not `same` as `base`'s: what a
    /// guard arm lowered from `base` wrote to the names around it (drift-map
    /// D8.2), each as `(frame, name, payload)` in frame then name order. A
    /// name the arm left poisoned is not a write ([`Self::poisoned_since`]).
    pub fn written_since(
        &self,
        base: &Self,
        same: impl Fn(&T, &T) -> bool,
    ) -> Vec<(usize, String, T)> {
        let mut out = Vec::new();
        for (i, (now, was)) in self.scopes.iter().zip(&base.scopes).enumerate() {
            for (name, p) in &now.bindings {
                if now.poisoned.contains_key(name) {
                    continue;
                }
                if let Some(q) = was.bindings.get(name)
                    && (!same(p, q) || was.poisoned.contains_key(name))
                {
                    out.push((i, name.clone(), p.clone()));
                }
            }
        }
        out
    }

    /// The binding of `name` in frame `frame` and whether it is poisoned.
    pub fn at(&self, frame: usize, name: &str) -> Option<(&T, bool)> {
        let s = self.scopes.get(frame)?;
        s.bindings
            .get(name)
            .map(|p| (p, s.poisoned.contains_key(name)))
    }

    /// Rebind `name` in frame `frame` (a write [`Self::written_since`] gave),
    /// readable again.
    pub fn rebind_at(&mut self, frame: usize, name: &str, payload: T) {
        if let Some(s) = self.scopes.get_mut(frame) {
            s.bindings.insert(name.to_string(), payload);
            s.poisoned.remove(name);
        }
    }

    /// Poison `name` in frame `frame` (a mark [`Self::poisoned_since`] gave).
    pub fn poison_at(&mut self, frame: usize, name: &str) {
        if let Some(s) = self.scopes.get_mut(frame)
            && s.bindings.contains_key(name)
        {
            s.poisoned.insert(name.to_string(), ());
        }
    }
}
