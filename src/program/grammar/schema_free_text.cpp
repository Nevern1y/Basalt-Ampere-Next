// src/program/grammar/schema_free_text.cpp - free-text rules for raw XML-style tool parameter values.
#include "schema_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::program::grammar {
namespace {

std::string hex_escape(unsigned char c) {
    static const char* h = "0123456789abcdef";
    return std::string("\\x") + h[c >> 4] + h[c & 15];
}

// The UTF-8 characters of `s`: a grammar's literals and classes read characters, not bytes.
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) ++n;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::string join_alts(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

const std::string kWhitespace = " \t\r\n";

void add_leading_step(std::vector<std::string>& lead, std::vector<std::string>& brace, const std::string& prefix,
                      const std::string& ch, size_t next) {
    const std::string lit = gbnf_format_literal(ch);
    const std::string id = std::to_string(next);
    const bool space = ch.size() == 1 && kWhitespace.find(ch[0]) != std::string::npos;
    if (ch == "{") {
        lead.push_back(lit + " " + prefix + "brace-" + id);
    } else {
        lead.push_back(lit + " " + prefix + (space ? "lead-" : "") + id);
    }
    if (ch != "\"" && ch != "}") {
        brace.push_back(lit + " " + prefix + (space ? "brace-" : "") + id);
    }
}

// In a text-or-object union a leading '{' belongs to the JSON branch only when followed by '"' or '}' (ignoring
// ASCII whitespace). Keep the tag automaton active through leading whitespace and any whitespace after '{', then
// continue in the normal text rule after any other non-whitespace character.
void add_leading_rule(SchemaConverter& c, std::vector<std::string>& lead, std::vector<std::string>& brace,
                      const std::string& prefix, const std::set<std::string>& alpha, const std::string& excluded,
                      size_t state, bool can_end) {
    for (char ch : kWhitespace)
        if (!alpha.count(std::string(1, ch))) add_leading_step(lead, brace, prefix, std::string(1, ch), 0);
    if (!alpha.count("{")) lead.push_back("\"{\" " + prefix + "brace-0");
    lead.push_back("[^" + excluded + "\\x7b\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    brace.push_back("[^" + excluded + "\\x22\\x7d\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    if (can_end) {
        lead.push_back("\"\"");
        brace.push_back("\"\"");
    }
    c.add_rule(prefix + "lead-" + std::to_string(state), join_alts(lead, " | "));
    c.add_rule(prefix + "brace-" + std::to_string(state), join_alts(brace, " | "));
}

// Text that never contains the closing tag: a KMP automaton over the tag's characters, one rule per matched length.
// The tag's last character is the one move the automaton refuses.
std::string add_free_text(SchemaConverter& c, const std::string& tag, bool reserve_object) {
    const std::vector<std::string> chars = utf8_chars(tag);
    size_t n = chars.size();
    std::set<std::string> alpha(chars.begin(), chars.end());
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            std::vector<std::string> seen(chars.begin(), chars.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(chars.begin(), chars.begin() + (std::ptrdiff_t) k, seen.end() - (std::ptrdiff_t) k)) --k;
            if (k == n) continue;
            alts.push_back(gbnf_format_literal(a) + " free-text-" + std::to_string(k));
            if (reserve_object) add_leading_step(lead, brace, "free-text-", a, k);
        }
        alts.push_back("[^" + excluded + "] free-text-0");
        alts.push_back("\"\"");
        c.add_rule("free-text-" + std::to_string(i), join_alts(alts, " | "));
        if (reserve_object) add_leading_rule(c, lead, brace, "free-text-", alpha, excluded, i, true);
    }
    return reserve_object ? "free-text-lead-0" : "free-text-0";
}

// Text that never contains any of `tags`: an Aho-Corasick automaton over the tags' characters, one rule per trie
// node; the move that would complete a tag is the one refused. The text may not end in a state reached by one of
// `no_end`. For the Qwen form the tags are the sequences that really end a value, so a value may hold a literal
// closing tag (an XML file, code that prints the tag), the way the output parser reads it.
// `stem`: the parameter tag without its '=' ("<parameter"). A model that misspells the next parameter's tag (`<parameter path>`,
// `<parameter/path>`, `<parameter"path>`, `<parameter =path>`) must not have it taken as text of this value. XML text looks
// the same up to there; what tells them apart is that its closing tag closes an element the value opened (`<parameter
// name="a">1</parameter>`). So behind a close that closes nothing in the value, the stem goes on only as a longer name
// (`<parameters`), and '=' remains for the model to write the tag it meant; the value does not end there either. The output parser reads values by the same rule.
std::string add_free_text_any(SchemaConverter& c, const std::vector<std::string>& tags, const std::string& prefix,
                              const std::vector<std::string>& no_end, bool reserve_object, const std::string& close,
                              const std::string& stem) {
    std::vector<std::map<std::string, int>> go(1);
    std::vector<bool> term(1, false);
    std::set<std::string> alpha;
    std::vector<std::string> text(1);   // what leads to each state from the first one
    std::vector<std::string> sequences = tags;
    if (!stem.empty()) {   // `stem` anywhere: a state of its own, not one to refuse
        sequences.push_back(stem);
        alpha.insert({">", "/", "\"", "'"});
    }
    for (const std::string& t : sequences) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            alpha.insert(ch);
            auto it = go[(size_t) s].find(ch);
            if (it == go[(size_t) s].end()) {
                go.emplace_back();
                term.push_back(false);
                text.push_back(text[(size_t) s] + ch);
                const int nxt = (int) go.size() - 1;
                go[(size_t) s][ch] = nxt;
                s = nxt;
            } else {
                s = it->second;
            }
        }
        if (&t != &sequences.back() || stem.empty()) term[(size_t) s] = true;
    }
    const std::string close_whitespace = " \t\r\n\v\f";
    for (char ch : close_whitespace) alpha.insert(std::string(1, ch));
    const size_t n = go.size();
    std::vector<int> fail(n, 0);
    std::vector<std::map<std::string, int>> delta(n);
    std::vector<int> order;
    for (const std::string& a : alpha) {
        auto it = go[0].find(a);
        delta[0][a] = it == go[0].end() ? 0 : it->second;
        if (it != go[0].end()) order.push_back(it->second);
    }
    for (size_t qi = 0; qi < order.size(); ++qi) {             // breadth first: a node's failure link is shallower
        const int s = order[qi];
        if (term[(size_t) fail[(size_t) s]]) term[(size_t) s] = true;
        for (const std::string& a : alpha) {
            auto it = go[(size_t) s].find(a);
            if (it != go[(size_t) s].end()) {
                fail[(size_t) it->second] = delta[(size_t) fail[(size_t) s]][a];
                delta[(size_t) s][a] = it->second;
                order.push_back(it->second);
            } else {
                delta[(size_t) s][a] = delta[(size_t) fail[(size_t) s]][a];
            }
        }
    }
    // The parser looks past whitespace following a close, even if the tag was inline. Its terminator therefore
    // remains possible across that whitespace. Keep a distinct line-close state for the strict final-state check.
    auto state_of = [&](const std::string& text) {
        int state = 0;
        for (const std::string& ch : utf8_chars(text)) state = go[(size_t) state].at(ch);
        return state;
    };
    for (const std::string& tag : close.empty() ? std::vector<std::string>{} : std::vector<std::string>{close, "\n" + close}) {
        const int closed = state_of(tag), padded = state_of(tag + "\n");
        for (char ch : close_whitespace) {
            delta[(size_t) closed][std::string(1, ch)] = padded;
            delta[(size_t) padded][std::string(1, ch)] = padded;
        }
    }
    // Beside the trie's state: what the value has open of an element named like the parameter tag. `closed`: the close just read
    // was that element's. One element, not a stack: XML with such an element inside another is refused at the inner one's end.
    enum Element { none, in_tag, tag_slash, in_dquote, in_squote, open, closed };
    struct At {
        int s;
        Element e;
        bool operator<(const At& o) const { return s != o.s ? s < o.s : e < o.e; }
    };
    const auto ends_in = [&](int s, const std::string& end) { return !end.empty() && text[(size_t) s].ends_with(end); };
    const auto behind_close = [&](int s) { return text[(size_t) s].find(close) != std::string::npos; };
    // whether the stem goes on as a longer element name; any character that is not ASCII counts
    const auto named = [](const std::string& ch) {
        const unsigned char u = (unsigned char) ch[0];
        return u >= 0x80 || (u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || u == '_' || u == '-';
    };
    const auto unopened = [&](const At& at) { return at.e == none && ends_in(at.s, stem) && behind_close(at.s); };
    // The state after `ch`, "" for a character outside `alpha`; s < 0: refused.
    const auto step = [&](const At& at, const std::string& ch) -> At {
        const int s = ch.empty() ? 0 : delta[(size_t) at.s].at(ch);
        if (term[(size_t) s]) return {-1, none};
        if (stem.empty()) return {s, none};
        if (ends_in(at.s, stem)) {
            if (unopened(at) && (ch.empty() || !named(ch))) return {-1, none};
            if (ch == ">") return {s, open};
            if (ch.size() == 1 && close_whitespace.find(ch[0]) != std::string::npos) return {s, in_tag};
        } else if (at.e == in_tag || at.e == tag_slash) {
            if (ch == "\"") return {s, in_dquote};
            if (ch == "'") return {s, in_squote};
            if (ch == ">") return {s, at.e == in_tag ? open : none};
            return {s, ch == "<" ? none : ch == "/" ? tag_slash : in_tag};
        } else if (at.e == in_dquote) {
            return {s, ch == "\"" ? in_tag : in_dquote};
        } else if (at.e == in_squote) {
            return {s, ch == "'" ? in_tag : in_squote};
        }
        if (ch == ">" && ends_in(s, close)) return {s, at.e == open ? closed : none};
        return {s, at.e == closed && !behind_close(s) ? none : at.e};
    };
    // the trie's own states keep their numbers; the others follow as they are reached
    std::map<At, size_t> number;
    std::vector<At> states;
    const auto number_of = [&](const At& at) {
        const auto [it, fresh] = number.emplace(at, states.size());
        if (fresh) states.push_back(at);
        return it->second;
    };
    for (size_t s = 0; s < n; ++s) (void) number_of({(int) s, none});
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    // the value is always followed by its close, so a text ending in a `no_end` sequence would read the close twice
    std::vector<bool> nonfinal(n, false);
    for (const std::string& t : no_end) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            auto it = delta[(size_t) s].find(ch);
            s = it == delta[(size_t) s].end() ? 0 : it->second;
        }
        nonfinal[(size_t) s] = true;
    }
    std::string name_rest;   // the characters a longer name goes on with, less those of `alpha`
    for (int c = '0'; c <= 'z'; ++c)
        if (const std::string ch(1, (char) c); named(ch) && !alpha.count(ch)) name_rest += ch;
    if (!alpha.count("-")) name_rest += "\\-";
    name_rest += "\\u0080-\\U0010ffff";
    for (size_t i = 0; i < states.size(); ++i) {
        const At at = states[i];
        if (term[(size_t) at.s]) continue;
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            const At t = step(at, a);
            if (t.s < 0) continue;
            const size_t next = number_of(t);
            alts.push_back(gbnf_format_literal(a) + " " + prefix + std::to_string(next));
            if (reserve_object) add_leading_step(lead, brace, prefix, a, next);
        }
        if (unopened(at)) alts.push_back("[" + name_rest + "] " + prefix + "0");
        else alts.push_back("[^" + excluded + "] " + prefix + std::to_string(number_of(step(at, ""))));
        const bool can_end = !nonfinal[(size_t) at.s] && !unopened(at);
        if (can_end) alts.push_back("\"\"");
        const std::string id = std::to_string(i);
        c.add_rule(prefix + id, join_alts(alts, " | "));
        if (!reserve_object) continue;
        if (i < n) {
            add_leading_rule(c, lead, brace, prefix, alpha, excluded, i, can_end);
        } else {   // only text leads here, so a value's leading rules never do; they only name these states
            for (const char* kind : {"lead-", "brace-"}) c.add_rule(prefix + kind + id, prefix + id);
        }
    }
    return prefix + (reserve_object ? "lead-0" : "0");
}

}  // namespace

std::string free_text_rule(SchemaConverter& c, const ToolForm& form, bool strict, bool reserve_object) {
    const std::string &text_end = form.text_end, &param_open = form.param_open, &fn_close = form.fn_close;
    if (!form.text_never.empty() && !text_end.empty()) {
        if (strict) return std::string();
        std::vector<std::string> tags = form.text_never;
        tags.push_back(text_end);
        return add_free_text_any(c, tags, "free-text-n-", {}, reserve_object, std::string(), std::string());
    }
    const std::string nl_close = "\n" + text_end + "\n";
    if (text_end.empty() || form.param_close != nl_close || param_open.empty() || fn_close.empty())
        return strict ? std::string() : add_free_text(c, text_end, reserve_object);
    // A real value close can be inline as well as on its own line. The output parser ignores intervening whitespace.
    // When required parameters remain, also rule out any closing tag after a parameter's close on its own line,
    // and a value ending in a close on its own line, so the model must write the remaining parameters.
    const std::string fn_end = strict ? fn_close.substr(0, 2) : fn_close;
    std::vector<std::string> tags;
    for (const std::string& close : {text_end, text_end + "\n", nl_close}) {
        tags.push_back(close + param_open);
        tags.push_back(close + (close == nl_close ? fn_end : fn_close));
    }
    const std::vector<std::string> no_end = strict ? std::vector<std::string>{nl_close.substr(0, nl_close.size() - 1)} :
                                                    std::vector<std::string>{};
    const std::string stem = param_open.size() > 1 && param_open.back() == '=' ? param_open.substr(0, param_open.size() - 1) : "";
    return add_free_text_any(c, tags, strict ? "free-text-s-" : "free-text-x-", no_end, reserve_object, text_end, stem);
}

}  // namespace basalt::program::grammar
